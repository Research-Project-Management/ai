"""Evidence retrieval node for the RAG workflow."""

from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.turn import dedupe_str_list
from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.capabilities.retrieval.coverage_matrix import (
    select_quota_stratified_passages,
)
from ai.agents.rag.capabilities.retrieval.engine import (
    RetrievalEngine,
    filter_and_repack,
)
from ai.agents.rag.capabilities.retrieval.fusion import _compute_effective_top_k
from ai.agents.rag.capabilities.retrieval.structure_reader import (
    order_preserving_repack,
)
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.state import RagState
from ai.shared.contracts.identity.space import validate_canonical_space_id


def merge_passages(
    previous: Sequence[RankedPassage],
    current: Sequence[RankedPassage],
    *,
    limit: int,
    source_ids: Sequence[str] = (),
    sub_queries: Sequence[str] = (),
    min_chunks_per_scoped_doc: int = 2,
) -> list[RankedPassage]:
    by_key: dict[tuple[str, str, int], RankedPassage] = {}
    for passage in (*previous, *current):
        key = (passage.source_type, passage.source_id, passage.chunk_index)
        existing = by_key.get(key)
        if existing is None or passage.rerank_score > existing.rerank_score:
            by_key[key] = passage
    merged = sorted(by_key.values(), key=lambda item: item.rerank_score, reverse=True)
    scoped_sources = tuple(dict.fromkeys(item.strip() for item in source_ids if item.strip()))
    effective_sources = scoped_sources or tuple(
        dict.fromkeys(item.source_id.strip() for item in (*previous, *current) if item.source_id)
    )
    if len(effective_sources) > 1:
        return select_quota_stratified_passages(
            merged,
            effective_sources,
            sub_queries=sub_queries,
            min_score=0.0,
            top_k=max(1, limit),
            min_chunks_per_scoped_doc=min_chunks_per_scoped_doc,
        )
    return merged[: max(1, limit)]


def build_retrieve_node(*, retrieval_engine: RetrievalEngine, agent_config: RagAgentConfig):
    async def retrieve(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        del config
        base_query = str(state.get("query") or "")
        standalone = str(state.get("standalone_query") or base_query)
        search_queries = state.get("search_queries") or [standalone]
        primary_query = (
            search_queries[0] if state.get("attempt", 1) > 1 and search_queries else standalone
        )
        source_ids = tuple(state.get("source_ids") or ())
        scoped_ids = tuple(dict.fromkeys(item.strip() for item in source_ids if item.strip()))
        viewport = list(state.get("viewport_passages") or ())
        if state.get("local_reader_fast_path") and viewport:
            ranked = sorted(viewport, key=lambda item: item.rerank_score, reverse=True)
            return {
                "passages": ranked,
                "ranked_desc": ranked,
                "seen_passages": ranked,
                "total_candidates": len(ranked),
            }
        if not scoped_ids and viewport:
            ranked = sorted(viewport, key=lambda item: item.rerank_score, reverse=True)
            return {
                "passages": ranked,
                "ranked_desc": ranked,
                "seen_passages": ranked,
                "total_candidates": len(ranked),
            }
        raw_space_id = str(state.get("space_id") or "").strip()
        if not raw_space_id:
            return {"passages": [], "ranked_desc": [], "seen_passages": [], "total_candidates": 0}
        space_id = validate_canonical_space_id(raw_space_id)
        batch = await retrieval_engine.retrieve(
            RetrievalQuery(
                space_id=space_id,
                primary_query=primary_query,
                expanded_queries=tuple(search_queries),
                source_types=tuple(state.get("source_types") or ()),
                source_ids=source_ids,
                escalate_context=(
                    state.get("attempt", 1) > 1
                    and 1 <= len(scoped_ids) <= 2
                    and state.get("evidence_verdict") == "ambiguous"
                ),
            )
        )
        ranked = list(batch.ranked_desc)
        passages = list(batch.passages)
        if viewport and (not ranked or state.get("attempt", 1) == 1):
            seen_keys = {(item.source_type, item.source_id, item.chunk_index) for item in ranked}
            extras = [
                item
                for item in viewport
                if (item.source_type, item.source_id, item.chunk_index) not in seen_keys
            ]
            ranked = sorted([*extras, *ranked], key=lambda item: item.rerank_score, reverse=True)
            passages = [*extras, *passages]
        if any(bool(item.metadata.get("self_route_mode")) for item in ranked):
            return {
                "passages": passages,
                "ranked_desc": ranked,
                "seen_passages": ranked,
                "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
            }
        previous = list(state.get("seen_passages") or ())
        if previous:
            merged = merge_passages(
                previous,
                ranked,
                limit=_compute_effective_top_k(
                    agent_config.max_merged_passages,
                    len(scoped_ids),
                    min_chunks_per_scoped_doc=retrieval_engine.min_chunks_per_scoped_doc,
                ),
                source_ids=scoped_ids,
                sub_queries=dedupe_str_list(
                    [standalone, *search_queries], max_items=len(search_queries) + 2
                ),
                min_chunks_per_scoped_doc=retrieval_engine.min_chunks_per_scoped_doc,
            )
            repacked, ranked = filter_and_repack(
                merged, min_score=0.0, top_k=len(merged), relative_ratio=0.0
            )
            passages = order_preserving_repack(ranked, repacked)
        return {
            "passages": list(passages),
            "ranked_desc": list(ranked),
            "seen_passages": list(ranked),
            "total_candidates": int(state.get("total_candidates", 0)) + batch.total_candidates,
        }

    return retrieve
