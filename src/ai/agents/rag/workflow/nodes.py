"""Workflow nodes for query transformation, retrieval, CRAG evaluation, and grounded answering."""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.retrieval.engine import RetrievalEngine, filter_and_repack
from ai.agents.rag.workflow.contracts import (
    ABSTENTION_RESPONSE,
    QueryTransformResult,
    RagAgentConfig,
)
from ai.agents.rag.workflow.grader import (
    AdaptiveEvidenceGrader,
    EvidenceGrader,
    build_grader,
)
from ai.agents.rag.workflow.prompts import (
    build_grounded_answer_prompt,
    build_query_transform_prompt,
    format_evidence_block,
)
from ai.agents.rag.workflow.router import classify_complexity
from ai.agents.rag.workflow.state import RagState
from ai.agents.rag.workflow.verifier import AnswerVerifier, build_verifier
from ai.shared.citations import select_indexed_citations
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, strip_reasoning, with_nostream
from ai.shared.workflow.synthesize import format_conversation_tail
from ai.shared.workflow.turn import dedupe_str_list


def _parse_query_transform(
    raw_text: str,
    *,
    fallback_query: str,
    max_queries: int,
) -> QueryTransformResult:
    payload = parse_json_object(raw_text)
    if payload is None:
        return QueryTransformResult(
            standalone_query=fallback_query, search_queries=(fallback_query,)
        )

    standalone = str(payload.get("standalone_query") or fallback_query).strip() or fallback_query
    queries = dedupe_str_list(payload.get("search_queries"), max_items=max_queries)

    if not queries:
        queries = [standalone]

    return QueryTransformResult(standalone_query=standalone, search_queries=tuple(queries))


_ABSTENTION_MARKERS: tuple[str, ...] = (
    "không có thông tin",
    "không tìm thấy",
    "không đề cập",
    "không ghi nhận",
    "not mentioned",
    "no information",
)


def _looks_like_abstention(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _ABSTENTION_MARKERS)


def _merge_passages(
    prev: list[RankedPassage],
    curr: list[RankedPassage],
    *,
    limit: int,
) -> list[RankedPassage]:
    """Deduplicate passages across hops by `(source_type, source_id, chunk_index)`, keeping top scores."""
    if not prev:
        return list(curr[:limit])
    if not curr:
        return list(prev[:limit])
    by_key: dict[tuple[str, str, int], RankedPassage] = {}
    for item in (*prev, *curr):
        key = (item.source_type, item.source_id, item.chunk_index)
        existing = by_key.get(key)
        if existing is None or item.rerank_score > existing.rerank_score:
            by_key[key] = item
    merged = sorted(by_key.values(), key=lambda p: p.rerank_score, reverse=True)
    return merged[: max(1, limit)]


def build_rag_nodes(
    *,
    llm: ChatRunnable,
    retrieval_engine: RetrievalEngine,
    agent_config: RagAgentConfig,
    grader: EvidenceGrader | None = None,
    verifier: AnswerVerifier | None = None,
) -> dict[str, Callable[..., Awaitable[dict[str, Any]]]]:
    """Build pure async LangGraph node callables for `rag_agent`."""
    active_grader: EvidenceGrader = build_grader(llm, agent_config, complex_grader=grader)
    active_verifier: AnswerVerifier = verifier or build_verifier(llm, agent_config)

    async def transform_query(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        query = str(state.get("query") or "")
        attempt = state.get("attempt", 0) + 1
        follow_ups = state.get("follow_up_queries") or []
        if attempt > 1 and follow_ups:
            standalone = str(state.get("standalone_query") or query)
            return {
                "attempt": attempt,
                "standalone_query": standalone,
                "search_queries": list(follow_ups[: agent_config.max_queries]),
                "follow_up_queries": [],
            }

        prior = state.get("search_queries") or []
        tail = state.get("conversation_tail") or []
        tail_block = format_conversation_tail(tail)
        scoped_titles = state.get("scoped_source_titles") or ()
        scoped_block = (
            f"Scoped attached document(s): {', '.join(scoped_titles)}\n"
            if scoped_titles
            else ""
        )
        missing_info = str(state.get("missing_info") or "")

        sys_prompt = build_query_transform_prompt(
            attempt=attempt,
            max_queries=agent_config.max_queries,
            prior_queries=prior,
            missing_info=missing_info,
        )
        response = await llm.ainvoke(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=f"{tail_block}{scoped_block}Current request: {query}"),
            ],
            config=with_nostream(config),
        )
        parsed = _parse_query_transform(
            extract_text(response.content),
            fallback_query=query,
            max_queries=agent_config.max_queries,
        )
        prior_usage = state.get("usage") or RunUsage()
        return {
            "attempt": attempt,
            "standalone_query": parsed.standalone_query,
            "search_queries": list(parsed.search_queries),
            "follow_up_queries": [],
            "usage": prior_usage.merge(RunUsage.from_message(response)),
        }

    async def retrieve_passages(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        del config
        base_query = str(state.get("query") or "")
        standalone = str(state.get("standalone_query") or base_query)
        space_id = str(state.get("space_id") or "")
        search_queries = state.get("search_queries") or [standalone]
        primary_query = (
            search_queries[0] if state.get("attempt", 1) > 1 and search_queries else standalone
        )
        batch = await retrieval_engine.retrieve(
            RetrievalQuery(
                space_id=space_id,
                primary_query=primary_query,
                expanded_queries=tuple(search_queries),
                source_types=tuple(state.get("source_types") or ()),
                source_ids=tuple(state.get("source_ids") or ()),
            )
        )
        prior_seen = list(state.get("seen_passages") or ())
        curr_ranked = list(batch.ranked_desc)
        if prior_seen and curr_ranked:
            merged_desc = _merge_passages(
                prior_seen,
                curr_ranked,
                limit=agent_config.max_merged_passages,
            )
            repacked, ranked_desc = filter_and_repack(
                merged_desc,
                min_score=0.0,
                top_k=agent_config.max_merged_passages,
                relative_ratio=0.0,
            )
            return {
                "passages": list(repacked),
                "ranked_desc": list(ranked_desc),
                "seen_passages": list(ranked_desc),
                "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
            }

        if not curr_ranked and prior_seen:
            repacked, ranked_desc = filter_and_repack(
                prior_seen,
                min_score=0.0,
                top_k=agent_config.max_merged_passages,
                relative_ratio=0.0,
            )
            return {
                "passages": list(repacked),
                "ranked_desc": list(ranked_desc),
                "seen_passages": list(ranked_desc),
                "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
            }

        return {
            "passages": list(batch.passages),
            "ranked_desc": curr_ranked,
            "seen_passages": curr_ranked,
            "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
        }

    async def evaluate_crag(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        ranked_desc = state.get("ranked_desc") or []
        attempt = state.get("attempt", 1)
        query = str(state.get("standalone_query") or state.get("query") or "")
        complexity = state.get("complexity") or classify_complexity(
            query=query,
            source_ids=tuple(state.get("source_ids") or ()),
        )
        if isinstance(active_grader, AdaptiveEvidenceGrader):
            verdict = await active_grader.grade_for_complexity(
                complexity=complexity,
                query=query,
                passages=ranked_desc,
                attempt=attempt,
                config=config,
            )
        else:
            verdict = await active_grader.grade(
                query=query,
                passages=ranked_desc,
                attempt=attempt,
                config=config,
            )
        prior_usage = state.get("usage") or RunUsage()
        merged_usage = prior_usage.merge(verdict.usage)

        if verdict.sufficient:
            return {
                "abstain": False,
                "complexity": complexity,
                "next_route": "answer",
                "missing_info": "",
                "follow_up_queries": [],
                "usage": merged_usage,
            }
        if attempt < agent_config.max_attempts:
            return {
                "abstain": False,
                "complexity": complexity,
                "next_route": "retry",
                "missing_info": verdict.missing,
                "follow_up_queries": list(verdict.follow_up_queries),
                "usage": merged_usage,
            }
        return {
            "abstain": not bool(ranked_desc),
            "complexity": complexity,
            "next_route": "answer",
            "missing_info": verdict.missing,
            "follow_up_queries": [],
            "usage": merged_usage,
        }

    async def generate_answer(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        ranked_desc = state.get("ranked_desc") or []
        passages_repacked = state.get("passages") or []
        if state.get("abstain", False) or not ranked_desc:
            return {
                "final_answer": ABSTENTION_RESPONSE,
                "citations": [],
                "abstain": True,
                "verified": True,
            }

        standalone = str(state.get("standalone_query") or state.get("query") or "")
        orig_query = str(state.get("query") or "").strip()
        user_prompt = format_evidence_block(
            query=standalone,
            original_query=orig_query if orig_query and orig_query != standalone else None,
            passages_repacked=passages_repacked,
            ranked_desc=ranked_desc,
        )
        response = await llm.ainvoke(
            [
                SystemMessage(content=build_grounded_answer_prompt()),
                HumanMessage(content=user_prompt),
            ],
            config=config,
        )
        draft_text = strip_reasoning(extract_text(response.content))
        verify_res = await active_verifier.verify(
            query=standalone,
            answer=draft_text,
            passages=ranked_desc,
            config=config,
        )
        answer_text = verify_res.answer
        all_citations = [passage.to_citation() for passage in ranked_desc]
        citations = select_indexed_citations(
            answer_text, all_citations, allow_legacy_fallback=False
        )
        if (
            not citations
            and all_citations
            and answer_text.strip()
            and not _looks_like_abstention(answer_text)
        ):
            seen_sources: set[tuple[str, str]] = set()
            for cite in all_citations:
                key = (cite.source_id, cite.title)
                if key not in seen_sources:
                    seen_sources.add(key)
                    citations.append(cite)
                    if len(citations) >= 3:
                        break
        prior_usage = state.get("usage") or RunUsage()
        merged_usage = prior_usage.merge(RunUsage.from_message(response)).merge(verify_res.usage)
        return {
            "final_answer": answer_text,
            "citations": citations,
            "abstain": False,
            "verified": verify_res.faithful,
            "usage": merged_usage,
        }

    return {
        "transform_query": transform_query,
        "retrieve_passages": retrieve_passages,
        "evaluate_crag": evaluate_crag,
        "generate_answer": generate_answer,
    }
