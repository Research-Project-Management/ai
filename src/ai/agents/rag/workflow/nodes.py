"""Workflow nodes for query transformation, retrieval, CRAG evaluation, and grounded answering."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.retrieval.coverage_matrix import (
    RetrievalCoverageMatrix,
    select_quota_stratified_passages,
)
from ai.agents.rag.retrieval.engine import RetrievalEngine, filter_and_repack
from ai.agents.rag.retrieval.fusion import _compute_effective_top_k
from ai.agents.rag.retrieval.structure_reader import order_preserving_repack
from ai.agents.rag.workflow.contracts import (
    ABSTENTION_RESPONSE,
    QueryTransformResult,
    RagAgentConfig,
)
from ai.agents.rag.workflow.coverage_rescue import (
    enforce_missing_source_rescue,
    resolve_source_title_map,
)
from ai.agents.rag.workflow.grader import (
    AdaptiveEvidenceGrader,
    EvidenceGrader,
    HeuristicGrader,
    LlmEvidenceGrader,
    build_grader,
)
from ai.agents.rag.workflow.prompts import (
    build_grounded_answer_prompt,
    build_query_transform_prompt,
    format_evidence_block,
)
from ai.agents.rag.workflow.router import classify_complexity
from ai.agents.rag.workflow.state import RagState
from ai.agents.rag.workflow.verifier import (
    AdaptiveFaithfulnessVerifier,
    AnswerVerifier,
    build_verifier,
)
from ai.shared.contracts.citations import select_indexed_citations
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
    prev: Sequence[RankedPassage],
    curr: Sequence[RankedPassage],
    *,
    limit: int,
    source_ids: Sequence[str] = (),
    sub_queries: Sequence[str] = (),
    min_chunks_per_scoped_doc: int = 2,
) -> list[RankedPassage]:
    """Deduplicate passages across hops and preserve minority-source quota via 2D stratification."""
    effective_limit = max(1, limit)
    if not prev and not curr:
        return []
    by_key: dict[tuple[str, str, int], RankedPassage] = {}
    for item in (*prev, *curr):
        key = (item.source_type, item.source_id, item.chunk_index)
        existing = by_key.get(key)
        if existing is None or item.rerank_score > existing.rerank_score:
            by_key[key] = item
    merged = sorted(by_key.values(), key=lambda p: p.rerank_score, reverse=True)
    distinct_scoped = tuple(dict.fromkeys(s.strip() for s in source_ids if s.strip()))
    effective_sources = distinct_scoped or tuple(
        dict.fromkeys(p.source_id.strip() for p in (*prev, *curr) if p.source_id.strip())
    )
    if len(effective_sources) > 1:
        return select_quota_stratified_passages(
            merged,
            effective_sources,
            sub_queries=sub_queries,
            min_score=0.0,
            top_k=effective_limit,
            min_chunks_per_scoped_doc=min_chunks_per_scoped_doc,
        )
    return merged[:effective_limit]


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

        scoped_ids = state.get("source_ids") or ()
        if (
            attempt == 1
            and agent_config.enable_adaptive_routing
            and bool(state.get("supervisor_delegated"))
            and query.strip()
            and query.isascii()
            and classify_complexity(query=query, source_ids=scoped_ids) == "simple"
        ):
            clean_q = query.strip()
            return {
                "attempt": attempt,
                "standalone_query": clean_q,
                "search_queries": [clean_q],
                "complexity": "simple",
            }

        prior = state.get("search_queries") or []
        tail_block = format_conversation_tail(state.get("conversation_tail") or [])
        scoped_titles = state.get("scoped_source_titles") or ()
        scoped_block = (
            f"Scoped attached document(s): {', '.join(scoped_titles)}\n" if scoped_titles else ""
        )
        sys_prompt = build_query_transform_prompt(
            attempt=attempt,
            max_queries=agent_config.max_queries,
            prior_queries=prior,
            missing_info=str(state.get("missing_info") or ""),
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
        scoped_ids = tuple(state.get("source_ids") or ())
        distinct_scoped = tuple(dict.fromkeys(s.strip() for s in scoped_ids if s.strip()))
        viewport_passages = list(state.get("viewport_passages") or ())
        if not distinct_scoped and viewport_passages:
            sorted_vp = sorted(viewport_passages, key=lambda p: p.rerank_score, reverse=True)
            return {
                "passages": sorted_vp,
                "ranked_desc": sorted_vp,
                "seen_passages": sorted_vp,
                "total_candidates": len(sorted_vp),
            }
        active_queries = dedupe_str_list(
            [standalone, *search_queries], max_items=len(search_queries) + 2
        )
        should_escalate = (
            state.get("attempt", 1) > 1
            and 1 <= len(distinct_scoped) <= 2
            and state.get("crag_verdict") == "ambiguous"
        )
        batch = await retrieval_engine.retrieve(
            RetrievalQuery(
                space_id=space_id,
                primary_query=primary_query,
                expanded_queries=tuple(search_queries),
                source_types=tuple(state.get("source_types") or ()),
                source_ids=scoped_ids,
                escalate_context=should_escalate,
            )
        )
        merge_limit = _compute_effective_top_k(
            agent_config.max_merged_passages,
            len(distinct_scoped),
            min_chunks_per_scoped_doc=retrieval_engine.min_chunks_per_scoped_doc,
        )
        prior_seen = list(state.get("seen_passages") or ())
        curr_ranked = list(batch.ranked_desc)
        curr_passages = list(batch.passages)
        if viewport_passages and (not curr_ranked or state.get("attempt", 1) == 1):
            seen_keys = {(p.source_type, p.source_id, p.chunk_index) for p in curr_ranked}
            extra_vp = [
                vp
                for vp in viewport_passages
                if (vp.source_type, vp.source_id, vp.chunk_index) not in seen_keys
            ]
            if extra_vp:
                curr_ranked = sorted(
                    [*extra_vp, *curr_ranked], key=lambda p: p.rerank_score, reverse=True
                )
                curr_passages = [*extra_vp, *curr_passages]
        if any(bool(p.metadata.get("self_route_mode")) for p in curr_ranked):
            return {
                "passages": curr_passages,
                "ranked_desc": curr_ranked,
                "seen_passages": curr_ranked,
                "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
            }
        if prior_seen:
            merged_desc = _merge_passages(
                prior_seen,
                curr_ranked,
                limit=merge_limit,
                source_ids=distinct_scoped,
                sub_queries=active_queries,
                min_chunks_per_scoped_doc=retrieval_engine.min_chunks_per_scoped_doc,
            )
            repacked, ranked_desc = filter_and_repack(
                merged_desc, min_score=0.0, top_k=merge_limit, relative_ratio=0.0
            )
            repacked = order_preserving_repack(ranked_desc, repacked)
            return {
                "passages": list(repacked),
                "ranked_desc": list(ranked_desc),
                "seen_passages": list(ranked_desc),
                "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
            }

        return {
            "passages": curr_passages,
            "ranked_desc": curr_ranked,
            "seen_passages": curr_ranked,
            "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
        }

    async def evaluate_crag(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        ranked_desc = state.get("ranked_desc") or []
        attempt = state.get("attempt", 1)
        query = str(state.get("standalone_query") or state.get("query") or "")
        scoped_ids = tuple(
            dict.fromkeys(s.strip() for s in (state.get("source_ids") or ()) if s.strip())
        )
        search_queries = tuple(state.get("search_queries") or ([query] if query else ()))
        scoped_titles = tuple(state.get("scoped_source_titles") or ())
        title_map = resolve_source_title_map(
            scoped_ids, scoped_titles, state.get("source_title_map")
        )
        matrix = RetrievalCoverageMatrix.from_passages(
            ranked_desc,
            scoped_source_ids=scoped_ids,
            sub_queries=search_queries,
            min_chunks_per_scoped_doc=retrieval_engine.min_chunks_per_scoped_doc,
        )
        complexity = state.get("complexity") or classify_complexity(
            query=query, source_ids=scoped_ids
        )
        if isinstance(active_grader, AdaptiveEvidenceGrader):
            verdict = await active_grader.grade_for_complexity(
                complexity=complexity,
                query=query,
                passages=ranked_desc,
                attempt=attempt,
                config=config,
                coverage_matrix=matrix,
                scoped_source_titles=scoped_titles,
                source_title_map=title_map,
            )
        elif isinstance(active_grader, (HeuristicGrader, LlmEvidenceGrader)):
            verdict = await active_grader.grade(
                query=query,
                passages=ranked_desc,
                attempt=attempt,
                config=config,
                coverage_matrix=matrix,
                scoped_source_titles=scoped_titles,
                source_title_map=title_map,
            )
        else:
            verdict = await active_grader.grade(
                query=query, passages=ranked_desc, attempt=attempt, config=config
            )

        if attempt <= 1 and len(scoped_ids) > 1 and matrix.missing_sources:
            verdict = enforce_missing_source_rescue(
                verdict,
                query=query,
                passages=ranked_desc,
                matrix=matrix,
                scoped_titles=scoped_titles,
                title_map=title_map,
                max_queries=agent_config.max_queries,
            )

        merged_usage = (state.get("usage") or RunUsage()).merge(verdict.usage)
        conf = verdict.effective_confidence
        if verdict.sufficient:
            return {
                "abstain": False,
                "crag_verdict": "correct",
                "complexity": complexity,
                "next_route": "answer",
                "missing_info": "",
                "follow_up_queries": [],
                "usage": merged_usage,
            }
        if attempt < agent_config.max_attempts:
            return {
                "abstain": False,
                "crag_verdict": conf,
                "complexity": complexity,
                "next_route": "retry",
                "missing_info": verdict.missing,
                "follow_up_queries": list(verdict.follow_up_queries),
                "usage": merged_usage,
            }
        should_abstain = not bool(ranked_desc) or conf == "incorrect"
        return {
            "abstain": should_abstain,
            "crag_verdict": "incorrect" if should_abstain else conf,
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
                "crag_verdict": "incorrect",
                "verified": True,
                "faithfulness_issues": [],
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
        crag_verdict = state.get("crag_verdict") or "correct"
        if isinstance(active_verifier, AdaptiveFaithfulnessVerifier):
            verify_res = await active_verifier.verify_for_context(
                query=standalone,
                answer=draft_text,
                passages=ranked_desc,
                config=config,
                crag_verdict=crag_verdict,
            )
        else:
            verify_res = await active_verifier.verify(
                query=standalone, answer=draft_text, passages=ranked_desc, config=config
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
        merged_usage = (
            (state.get("usage") or RunUsage())
            .merge(RunUsage.from_message(response))
            .merge(verify_res.usage)
        )
        return {
            "final_answer": answer_text,
            "citations": citations,
            "abstain": False,
            "crag_verdict": crag_verdict,
            "verified": verify_res.faithful,
            "faithfulness_issues": list(verify_res.issues),
            "usage": merged_usage,
        }

    return {
        "transform_query": transform_query,
        "retrieve_passages": retrieve_passages,
        "evaluate_crag": evaluate_crag,
        "generate_answer": generate_answer,
    }
