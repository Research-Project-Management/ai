"""Async LangGraph Node Container (`WebSearchNodes`) for `web_search_agent`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.capabilities.fetch.contracts import TERMINAL_SECURITY_BLOCKS
from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.ranking.contracts import BlockedSourceReport
from ai.agents.web_search.capabilities.ranking.deduplicator import deduplicate_hits
from ai.agents.web_search.capabilities.ranking.scorer import (
    score_search_hits,
    select_urls_for_deep_fetch,
)
from ai.agents.web_search.capabilities.ranking.triage import curate_evidence_batch
from ai.agents.web_search.capabilities.search.contracts import SearchHit, SearchQuery
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.capabilities.search.scope import is_url_in_scope
from ai.agents.web_search.prompting.prompts import (
    build_search_planner_prompt,
    build_web_synthesis_prompt,
    format_web_evidence_block,
)
from ai.agents.web_search.workflow.contracts import (
    WEB_ABSTENTION_RESPONSE,
    SearchMode,
    WebSearchAgentConfig,
)
from ai.agents.web_search.workflow.grader import CoverageGrader, build_coverage_grader
from ai.agents.web_search.workflow.grounding import (
    WebGrounding,
    claims_from_answer,
    evidence_from_web,
    links_from_citations,
)
from ai.agents.web_search.workflow.plan_parser import (
    build_fetch_requests,
    parse_search_plan,
)
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.citations.markers import (
    sanitize_citation_markers,
    select_indexed_citations,
)
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, strip_reasoning, with_nostream
from ai.shared.prompting.composer import build_prompt_message
from ai.shared.workflow.synthesize import format_conversation_tail
from ai.shared.workflow.turn import dedupe_str_list


def _format_abstention_with_blocks(blocked_sources: Sequence[BlockedSourceReport]) -> str:
    if not blocked_sources:
        return WEB_ABSTENTION_RESPONSE
    details = "\n".join(f"- {b.url} ({b.reason})" for b in blocked_sources)
    return (
        f"{WEB_ABSTENTION_RESPONSE}\n\n"
        f"Các nguồn bị chặn hoặc không thể truy cập trực tiếp:\n{details}"
    )


class WebSearchNodes:
    """Testable DI node suite wired for the `web_search_agent` subgraph."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        search_registry: SearchProviderRegistry,
        fetch_ladder: UrlFetchLadder,
        agent_config: WebSearchAgentConfig,
        grader: CoverageGrader | None = None,
    ) -> None:
        self._llm = llm
        self._search_registry = search_registry
        self._fetch_ladder = fetch_ladder
        self._cfg = agent_config
        self._grader: CoverageGrader = grader or build_coverage_grader(llm, agent_config)
        self._grounding = WebGrounding(llm)

    async def plan_search(self, state: WebSearchState, config: RunnableConfig) -> dict[str, Any]:
        """Determine search strategy (`direct_url` / `scholar` / `web` / `hybrid`) and sub-queries."""
        query = str(state.get("query") or "").strip()
        round_index = int(state.get("round_index", 0)) + 1
        seed_urls = state.get("seed_urls") or []
        mode_override = state.get("search_mode_override")

        if round_index == 1 and mode_override == "direct_url" and seed_urls:
            return {
                "round_index": round_index,
                "standalone_query": query,
                "planned_mode": "direct_url",
                "sub_queries": [],
            }

        follow_up = dedupe_str_list(
            list(state.get("follow_up_queries") or ()), max_items=self._cfg.max_sub_queries
        )
        if round_index > 1 and follow_up:
            prior_mode: SearchMode = state.get("planned_mode") or "hybrid"
            return {
                "round_index": round_index,
                "standalone_query": str(state.get("standalone_query") or query).strip() or query,
                "planned_mode": "hybrid" if prior_mode == "direct_url" else prior_mode,
                "sub_queries": follow_up,
                "follow_up_queries": [],
            }

        tail_block = format_conversation_tail(state.get("conversation_tail") or [])
        sys_prompt = build_search_planner_prompt(
            round_index=round_index,
            max_sub_queries=self._cfg.max_sub_queries,
            has_seed_urls=bool(seed_urls),
            prior_queries=state.get("sub_queries") or [],
            mode_override=mode_override,
            missing_info=str(state.get("missing_info") or "").strip(),
        )
        response = await self._llm.ainvoke(
            [
                build_prompt_message(sys_prompt),
                HumanMessage(content=f"{tail_block}Current request: {query}"),
            ],
            config=with_nostream(config),
        )
        parsed = parse_search_plan(
            extract_text(response.content),
            fallback_query=query,
            max_sub_queries=self._cfg.max_sub_queries,
            has_seed_urls=bool(seed_urls),
            mode_override=mode_override if round_index == 1 else None,
        )
        prior_usage = state.get("usage") or RunUsage()
        return {
            "round_index": round_index,
            "standalone_query": parsed.standalone_query,
            "planned_mode": parsed.mode,
            "sub_queries": list(parsed.sub_queries),
            "follow_up_queries": [],
            "usage": prior_usage.merge(RunUsage.from_message(response)),
        }

    async def execute_search_and_fetch(
        self, state: WebSearchState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run multi-provider search, deduplicate candidates, fetch URLs, and rank evidence."""
        del config
        base_query = str(state.get("query") or "")
        standalone = str(state.get("standalone_query") or base_query).strip()
        mode: SearchMode = state.get("planned_mode") or "hybrid"
        sub_queries = list(state.get("sub_queries") or ([standalone] if standalone else []))
        seed_urls = tuple(state.get("seed_urls") or ())
        allowed_domains = tuple(state.get("allowed_domains") or ())
        blocked_domains = tuple(state.get("blocked_domains") or ())
        client_sources = tuple(state.get("client_sources") or ())

        round_hits: tuple[SearchHit, ...] = ()
        search_status: str = "not_applicable"
        provider_failures: list[str] = []
        if mode != "direct_url" and sub_queries:
            category = "scholar" if mode == "scholar" else "web" if mode == "web" else "hybrid"
            queries = [
                SearchQuery(
                    query=q,
                    category=category,
                    max_results=self._cfg.max_results_per_provider,
                    allowed_domains=allowed_domains,
                    blocked_domains=blocked_domains,
                )
                for q in sub_queries
            ]
            search_execution = await self._search_registry.search_many_detailed(
                queries, timeout_seconds=self._cfg.search_timeout_seconds
            )
            round_hits = search_execution.hits
            provider_failures = list(search_execution.failed_providers)
            if round_hits:
                search_status = "results"
            elif provider_failures:
                search_status = "provider_unavailable"
            else:
                search_status = "no_results"

        all_hits = [
            hit
            for hit in deduplicate_hits([*(state.get("raw_hits") or []), *round_hits])
            if is_url_in_scope(
                hit.url, allowed_domains=allowed_domains, blocked_domains=blocked_domains
            )
        ]
        executed_queries = dedupe_str_list(
            [*(state.get("executed_queries") or []), *sub_queries], max_items=12
        )
        active_queries = dedupe_str_list(
            [standalone, *executed_queries] if standalone else [base_query, *executed_queries],
            max_items=13,
        )
        scored = score_search_hits(active_queries or [base_query], all_hits)
        to_fetch_hits = select_urls_for_deep_fetch(
            scored, max_deep_fetch=self._cfg.max_deep_fetch_urls, seed_urls=seed_urls
        )
        fetch_requests = build_fetch_requests(
            seed_urls=seed_urls,
            client_sources=client_sources,
            to_fetch_hits=to_fetch_hits,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
        fetch_results = await self._fetch_ladder.fetch_many(fetch_requests)
        batch = curate_evidence_batch(
            query=standalone or base_query,
            queries=active_queries,
            hits=all_hits,
            fetch_results=fetch_results,
            seed_urls=seed_urls,
            allowed_domains=allowed_domains,
            top_k=self._cfg.top_k_evidence,
            min_score=self._cfg.min_relevance_score,
            already_deduplicated=True,
        )
        prior_blocked = list(state.get("blocked_sources") or [])
        seen_blocked = {(item.url, item.reason) for item in prior_blocked}
        merged_blocked = list(prior_blocked)
        for item in batch.blocked_sources:
            if (item.url, item.reason) not in seen_blocked:
                seen_blocked.add((item.url, item.reason))
                merged_blocked.append(item)
        return {
            "raw_hits": all_hits,
            "executed_queries": executed_queries,
            "repacked_evidence": list(batch.repacked),
            "ranked_desc": list(batch.ranked_desc),
            "blocked_sources": merged_blocked,
            "search_status": search_status,
            "search_provider_failures": provider_failures,
        }

    async def evaluate_coverage(
        self, state: WebSearchState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Decide whether curated evidence satisfies coverage threshold or warrants retry."""
        ranked = state.get("ranked_desc") or []
        round_index = int(state.get("round_index", 1))
        query = str(state.get("standalone_query") or state.get("query") or "")
        verdict = await self._grader.grade(
            query=query, evidence=ranked, round_index=round_index, config=config
        )
        merged_usage = (state.get("usage") or RunUsage()).merge(verdict.usage)

        if verdict.sufficient:
            return {
                "abstain": False,
                "next_route": "answer",
                "missing_info": "",
                "follow_up_queries": [],
                "usage": merged_usage,
            }

        blocked = state.get("blocked_sources") or []
        if (
            not ranked
            and blocked
            and all(item.reason in TERMINAL_SECURITY_BLOCKS for item in blocked)
        ):
            return {
                "abstain": True,
                "next_route": "answer",
                "missing_info": verdict.missing,
                "follow_up_queries": [],
                "usage": merged_usage,
            }

        if round_index < self._cfg.max_rounds:
            return {
                "abstain": False,
                "next_route": "retry",
                "missing_info": verdict.missing,
                "follow_up_queries": list(verdict.follow_up_queries),
                "usage": merged_usage,
            }
        return {
            "abstain": not bool(ranked),
            "next_route": "answer",
            "missing_info": verdict.missing,
            "follow_up_queries": [],
            "usage": merged_usage,
        }

    async def synthesize_answer(
        self, state: WebSearchState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Synthesize cited answer from ranked evidence or return transparent abstention."""
        ranked_desc = state.get("ranked_desc") or []
        repacked = state.get("repacked_evidence") or []
        blocked = state.get("blocked_sources") or []
        if state.get("abstain", False) or not ranked_desc:
            return {
                "final_answer": _format_abstention_with_blocks(blocked),
                "citations": [],
                "abstain": True,
                "verified": True,
            }

        raw_query = str(state.get("query") or "").strip()
        standalone = str(state.get("standalone_query") or "").strip()
        missing_info = str(state.get("missing_info") or "").strip()
        if raw_query and standalone and raw_query.lower() != standalone.lower():
            query = f"{raw_query}\n(Resolved search context: {standalone})"
        else:
            query = raw_query or standalone
        user_prompt = format_web_evidence_block(
            query=query,
            repacked=repacked,
            ranked_desc=ranked_desc,
            blocked_sources=blocked,
            missing_info=missing_info,
        )
        sys_prompt = build_web_synthesis_prompt(
            has_blocked_sources=bool(blocked),
            has_partial_coverage=bool(missing_info),
        )
        response = await self._llm.ainvoke(
            [build_prompt_message(sys_prompt), HumanMessage(content=user_prompt)],
            config=config,
        )
        raw_answer = strip_reasoning(extract_text(response.content))
        answer_text, _, phantom_count = sanitize_citation_markers(
            raw_answer, valid_indices=frozenset(range(1, len(ranked_desc) + 1))
        )
        citations = select_indexed_citations(
            answer_text,
            [item.to_citation() for item in ranked_desc],
        )
        prior_usage = state.get("usage") or RunUsage()
        return {
            "final_answer": answer_text,
            "citations": citations,
            "abstain": False,
            "verified": phantom_count == 0,
            "usage": prior_usage.merge(RunUsage.from_message(response)),
        }

    async def assess_grounding(
        self, state: WebSearchState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Assess every generated claim against only the evidence it cited."""
        evidence = evidence_from_web(state.get("ranked_desc") or [])
        claims = claims_from_answer(
            str(state.get("final_answer") or ""), max_index=len(evidence)
        )
        links = links_from_citations(claims, evidence)
        assessed, usage = await self._grounding.assess(
            claims=claims, evidence=evidence, links=links, config=config
        )
        return {
            "claims": claims,
            "evidence": evidence,
            "support_links": assessed,
            "usage": (state.get("usage") or RunUsage()).merge(usage),
        }

    async def release_answer(
        self, state: WebSearchState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Project grounded answer, citations, and release decision to workflow state."""
        del config
        return self._grounding.release(
            answer=str(state.get("final_answer") or ""),
            claims=state.get("claims") or [],
            evidence=state.get("evidence") or [],
            links=state.get("support_links") or [],
            abstained=bool(state.get("abstain", False)),
        )


__all__ = ["WebSearchNodes"]
