"""Read-side RetrievalEngine: parallel multi-query RRF merge, rerank, and reverse repack."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from ai.agents.rag.retrieval.contracts import (
    RankedPassage,
    Reranker,
    RetrievalBatch,
    RetrievalQuery,
)
from ai.agents.rag.retrieval.coverage_matrix import select_quota_stratified_passages
from ai.agents.rag.retrieval.fusion import (
    _MAX_MULTI_DOC_TOP_K,
    _MIN_CHUNKS_PER_SCOPED_DOC,
    _compute_effective_top_k,
    _deduplicate_queries,
    _fuse_rrf,
    _select_rerank_pool,
)
from ai.agents.rag.retrieval.temporal import (
    _apply_temporal_adjustment,
    _is_current_state_query,
    _is_overview_query,
    _is_timeline_query,
)
from ai.agents.rag.retrieval.window_expansion import expand_neighbor_windows
from ai.shared.contracts.knowledge import KnowledgeHit, KnowledgeStore
from ai.shared.contracts.session import estimate_tokens
from ai.shared.resilience.tool_runner import execute_tool_safely
from ai.shared.retrieval.ordering import (
    DEFAULT_RELATIVE_CUTOFF,
    edge_priority_reorder,
    pack_evidence,
)


def filter_and_repack(
    ranked_desc: Sequence[RankedPassage],
    *,
    min_score: float,
    top_k: int,
    relative_ratio: float = DEFAULT_RELATIVE_CUTOFF,
) -> tuple[tuple[RankedPassage, ...], tuple[RankedPassage, ...]]:
    """Filter distractors (abs + relative floor) and return `(edge_repacked, descending)` views."""
    return pack_evidence(
        ranked_desc,
        score_fn=lambda p: p.rerank_score,
        min_score=min_score,
        relative_ratio=relative_ratio,
        max_items=max(0, top_k),
    )


class RetrievalEngine:
    """Deep IR engine reusable by both `/knowledge/search` and Specialist Agents."""

    def __init__(
        self,
        *,
        knowledge_store: KnowledgeStore,
        reranker: Reranker,
        candidate_pool_size: int = 48,
        default_top_k: int = 6,
        default_min_score: float = 0.05,
        min_chunks_per_scoped_doc: int = _MIN_CHUNKS_PER_SCOPED_DOC,
        max_multi_doc_top_k: int = _MAX_MULTI_DOC_TOP_K,
        full_context_max_tokens: int = 0,
        neighbor_window: int = 1,
        neighbor_max_anchors: int = 4,
        neighbor_max_tokens: int = 900,
    ) -> None:
        self._knowledge_store = knowledge_store
        self._reranker = reranker
        self._candidate_pool_size = candidate_pool_size
        self._default_top_k = default_top_k
        self._default_min_score = default_min_score
        self._min_chunks_per_scoped_doc = max(1, min_chunks_per_scoped_doc)
        self._max_multi_doc_top_k = max(2, max_multi_doc_top_k)
        self._full_context_max_tokens = max(0, full_context_max_tokens)
        self._neighbor_window = max(0, neighbor_window)
        self._neighbor_max_anchors = max(0, neighbor_max_anchors)
        self._neighbor_max_tokens = max(256, neighbor_max_tokens)

    @property
    def min_chunks_per_scoped_doc(self) -> int:
        """Minimum passage quota reserved per scoped document in multi-doc retrieval."""
        return self._min_chunks_per_scoped_doc

    async def retrieve(self, query: RetrievalQuery) -> RetrievalBatch:
        """Execute parallel scoped queries, fuse via RRF, rerank, and reverse-repack."""
        queries = _deduplicate_queries(query.primary_query, query.expanded_queries)
        if not queries:
            return RetrievalBatch(passages=(), ranked_desc=(), total_candidates=0)

        distinct_sources = tuple(dict.fromkeys(s.strip() for s in query.source_ids if s.strip()))
        is_multi_source = len(distinct_sources) > 1
        base_top_k = query.top_k or self._default_top_k
        top_k = _compute_effective_top_k(
            base_top_k,
            len(distinct_sources),
            min_chunks_per_scoped_doc=self._min_chunks_per_scoped_doc,
            max_multi_doc_top_k=self._max_multi_doc_top_k,
        )
        pool_limit = query.candidate_pool_size or self._candidate_pool_size
        search_limit = (
            min(max(pool_limit, top_k * 2, len(distinct_sources) * 32), 256)
            if is_multi_source and query.candidate_pool_size is None
            else (max(pool_limit, top_k * 2) if is_multi_source else pool_limit)
        )
        min_score = self._default_min_score if query.min_score is None else query.min_score

        search_coros = [
            execute_tool_safely(
                self._knowledge_store.search,
                space_id=query.space_id,
                query=q_text,
                limit=search_limit,
                source_types=query.source_types,
                source_ids=query.source_ids,
            )
            for q_text in queries
        ]
        raw_batches = list(await asyncio.gather(*search_coros))
        if is_multi_source and any(len(b) >= search_limit for b in raw_batches):
            raw_batches = await self._supplement_starved_sources(
                raw_batches,
                query=query,
                primary_q=queries[0],
                distinct_sources=distinct_sources,
            )
        fused_candidates = _fuse_rrf(
            raw_batches,
            stratified=is_multi_source,
            query_labels=queries,
        )
        if not fused_candidates:
            return RetrievalBatch(passages=(), ranked_desc=(), total_candidates=0)

        combined_query = " ".join((query.primary_query, *query.expanded_queries))
        if 1 <= len(distinct_sources) <= 2 and (
            _is_overview_query(combined_query)
            or self._fits_full_context(fused_candidates, pool_limit=search_limit)
        ):
            return self._build_overview_batch(
                fused_candidates,
                distinct_sources=distinct_sources,
                sub_queries=queries,
                top_k=top_k,
                min_score=min_score,
            )

        return await self._rerank_and_pack(
            space_id=query.space_id,
            primary_query=query.primary_query,
            combined_query=combined_query,
            sub_queries=queries,
            fused_candidates=fused_candidates,
            distinct_sources=distinct_sources,
            pool_limit=max(pool_limit, top_k * 2) if is_multi_source else pool_limit,
            top_k=top_k,
            min_score=min_score,
        )

    async def _supplement_starved_sources(
        self,
        raw_batches: list[list[KnowledgeHit]],
        *,
        query: RetrievalQuery,
        primary_q: str,
        distinct_sources: Sequence[str],
    ) -> list[list[KnowledgeHit]]:
        """Fetch targeted candidates for scoped sources starved out of a saturated global pool."""
        counts: dict[str, int] = {src: 0 for src in distinct_sources}
        for batch in raw_batches:
            for hit in batch:
                if hit.source_id in counts:
                    counts[hit.source_id] += 1
        starved = [src for src, count in counts.items() if count < self._min_chunks_per_scoped_doc]
        if not starved:
            return raw_batches
        supplement_coros = [
            execute_tool_safely(
                self._knowledge_store.search,
                space_id=query.space_id,
                query=primary_q,
                limit=max(4, self._min_chunks_per_scoped_doc * 2),
                source_types=query.source_types,
                source_ids=(src,),
            )
            for src in starved
        ]
        supplements = await asyncio.gather(*supplement_coros)
        augmented = list(raw_batches[0]) if raw_batches else []
        for extra in supplements:
            augmented.extend(extra)
        return [augmented, *raw_batches[1:]] if raw_batches else [augmented]

    def _fits_full_context(
        self,
        fused_candidates: Sequence[KnowledgeHit],
        *,
        pool_limit: int,
    ) -> bool:
        """Return True when 1-2 short scoped docs fit intact within `full_context_max_tokens`."""
        if self._full_context_max_tokens <= 0 or len(fused_candidates) >= pool_limit:
            return False
        total_tokens = 0
        for hit in fused_candidates:
            total_tokens += estimate_tokens(hit.content)
            if total_tokens > self._full_context_max_tokens:
                return False
        return True

    def _build_overview_batch(
        self,
        fused_candidates: Sequence[KnowledgeHit],
        *,
        distinct_sources: Sequence[str],
        sub_queries: Sequence[str],
        top_k: int,
        min_score: float,
    ) -> RetrievalBatch:
        overview_limit = max(top_k, self._max_multi_doc_top_k)
        candidate_passages = [
            RankedPassage.from_hit(h, rerank_score=max(h.score, min_score))
            for h in fused_candidates
        ]
        selected = (
            select_quota_stratified_passages(
                candidate_passages,
                distinct_sources,
                sub_queries=sub_queries,
                min_score=min_score,
                top_k=overview_limit,
                min_chunks_per_scoped_doc=self._min_chunks_per_scoped_doc,
            )
            if len(distinct_sources) > 1
            else candidate_passages[:overview_limit]
        )
        overview_passages = tuple(sorted(selected, key=lambda p: (p.source_id, p.chunk_index)))
        return RetrievalBatch(
            passages=overview_passages,
            ranked_desc=overview_passages,
            total_candidates=len(fused_candidates),
        )

    async def _rerank_and_pack(
        self,
        *,
        space_id: str,
        primary_query: str,
        combined_query: str,
        sub_queries: Sequence[str],
        fused_candidates: Sequence[KnowledgeHit],
        distinct_sources: Sequence[str],
        pool_limit: int,
        top_k: int,
        min_score: float,
    ) -> RetrievalBatch:
        is_current_query = _is_current_state_query(combined_query)
        is_timeline_query = (not is_current_query) and _is_timeline_query(combined_query)
        rerank_pool = _select_rerank_pool(
            fused_candidates,
            distinct_sources,
            pool_limit=pool_limit,
            min_chunks_per_scoped_doc=self._min_chunks_per_scoped_doc,
        )
        if len(distinct_sources) > 1:
            rerank_k = len(rerank_pool)
        elif is_current_query or is_timeline_query:
            rerank_k = min(len(rerank_pool), max(top_k * 2, 12))
        else:
            rerank_k = min(top_k, len(rerank_pool))
        rerank_query = (
            combined_query
            if bool(getattr(self._reranker, "prefers_expanded_query", False))
            else primary_query
        )
        reranked = await self._reranker.rerank(
            rerank_query,
            rerank_pool,
            top_k=rerank_k,
        )
        adjusted_reranked = _apply_temporal_adjustment(
            reranked,
            is_current_query=is_current_query,
            is_timeline_query=is_timeline_query,
        )
        final_candidates: Sequence[RankedPassage] = (
            select_quota_stratified_passages(
                adjusted_reranked,
                distinct_sources,
                sub_queries=sub_queries,
                min_score=min_score,
                top_k=top_k,
                min_chunks_per_scoped_doc=self._min_chunks_per_scoped_doc,
            )
            if len(distinct_sources) > 1
            else adjusted_reranked
        )
        repacked, ranked_desc = filter_and_repack(
            final_candidates,
            min_score=min_score,
            top_k=top_k,
            relative_ratio=0.0 if len(distinct_sources) > 1 else DEFAULT_RELATIVE_CUTOFF,
        )
        if ranked_desc and self._neighbor_window > 0 and self._neighbor_max_anchors > 0:
            expanded_desc = await expand_neighbor_windows(
                ranked_desc,
                knowledge_store=self._knowledge_store,
                space_id=space_id,
                window=self._neighbor_window,
                max_anchors=self._neighbor_max_anchors,
                max_tokens=self._neighbor_max_tokens,
            )
            if expanded_desc != ranked_desc:
                ranked_desc = expanded_desc
                repacked = edge_priority_reorder(ranked_desc)
        return RetrievalBatch(
            passages=repacked,
            ranked_desc=ranked_desc,
            total_candidates=len(fused_candidates),
        )


__all__ = ["RetrievalEngine", "filter_and_repack"]
