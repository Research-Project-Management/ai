"""Read-side RetrievalEngine: parallel multi-query RRF merge, rerank, and reverse repack."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

import httpx
import openai

from ai.agents.rag.capabilities.retrieval.contracts import (
    RankedPassage,
    Reranker,
    RetrievalBatch,
    RetrievalQuery,
)
from ai.agents.rag.capabilities.retrieval.coverage_matrix import (
    select_quota_stratified_passages,
)
from ai.agents.rag.capabilities.retrieval.fusion import (
    _MAX_MULTI_DOC_TOP_K,
    _MIN_CHUNKS_PER_SCOPED_DOC,
    _compute_effective_top_k,
    _deduplicate_queries,
    _fuse_rrf,
    _select_rerank_pool,
)
from ai.agents.rag.capabilities.retrieval.hot_bm25 import score_hot_chunks_bm25
from ai.agents.rag.capabilities.retrieval.hot_cache import SourceChunkCache
from ai.agents.rag.capabilities.retrieval.selection import (
    RetrievalSelectionPolicy,
    select_ranked_passages,
)
from ai.agents.rag.capabilities.retrieval.structure_reader import (
    build_document_outline,
    detect_page_range_target,
    detect_section_targets,
    expand_anchors_to_sections,
    has_structural_lookup_cue,
    order_preserving_repack,
    pack_ordered_hits_within_budget,
)
from ai.agents.rag.capabilities.retrieval.temporal import (
    _apply_temporal_adjustment,
    _is_current_state_query,
    _is_overview_query,
    _is_timeline_query,
)
from ai.agents.rag.capabilities.retrieval.window_expansion import (
    expand_neighbor_windows,
)
from ai.shared.contracts.knowledge import (
    KnowledgeHit,
    KnowledgeStore,
    SourceDocumentReader,
)
from ai.shared.contracts.session import estimate_tokens
from ai.shared.resilience.tool_runner import execute_tool_safely
from ai.shared.retrieval.ordering import (
    edge_priority_reorder,
)

_LOGGER = logging.getLogger(__name__)
_RETRIEVAL_DEGRADED_ERRORS = (TimeoutError, OSError, httpx.HTTPError, openai.APIError)


def filter_and_repack(
    ranked_desc: Sequence[RankedPassage],
    *,
    min_score: float,
    top_k: int,
    relative_ratio: float = 0.0,
    min_keep: int = 0,
) -> tuple[tuple[RankedPassage, ...], tuple[RankedPassage, ...]]:
    """Filter distractors (abs + relative floor) and return `(edge_repacked, descending)` views."""
    result = select_ranked_passages(
        list(ranked_desc),
        RetrievalSelectionPolicy(
            absolute_floor=min_score,
            relative_ratio=relative_ratio,
            max_items=max(0, top_k),
            min_keep=max(0, min_keep),
        ),
    )
    return result.repacked, result.ranked_desc


class RetrievalEngine:
    """Deep IR engine reusable by both `/knowledge/search` and Specialist Agents."""

    def __init__(
        self,
        *,
        knowledge_store: KnowledgeStore,
        reranker: Reranker,
        candidate_pool_size: int = 48,
        default_top_k: int = 6,
        default_min_score: float = 0.0,
        default_relative_cutoff: float = 0.0,
        min_chunks_per_scoped_doc: int = _MIN_CHUNKS_PER_SCOPED_DOC,
        max_multi_doc_top_k: int = _MAX_MULTI_DOC_TOP_K,
        full_context_max_tokens: int = 0,
        neighbor_window: int = 1,
        neighbor_max_anchors: int = 4,
        neighbor_max_tokens: int = 900,
        self_route_max_tokens: int = 12_000,
        redis_client: object | None = None,
        source_chunk_cache: SourceChunkCache | None = None,
        search_timeout_seconds: float = 8.0,
    ) -> None:
        self._knowledge_store = knowledge_store
        self._reranker = reranker
        self._candidate_pool_size = candidate_pool_size
        self._default_top_k = default_top_k
        self._default_min_score = default_min_score
        self._default_relative_cutoff = default_relative_cutoff
        self._min_chunks_per_scoped_doc = max(1, min_chunks_per_scoped_doc)
        self._max_multi_doc_top_k = max(2, max_multi_doc_top_k)
        self._full_context_max_tokens = max(0, full_context_max_tokens)
        self._neighbor_window = max(0, neighbor_window)
        self._neighbor_max_anchors = max(0, neighbor_max_anchors)
        self._neighbor_max_tokens = max(256, neighbor_max_tokens)
        self._self_route_max_tokens = max(256, self_route_max_tokens)
        self._source_chunk_cache = source_chunk_cache or SourceChunkCache(redis_client)
        self._search_timeout_seconds = max(0.5, float(search_timeout_seconds))

    @property
    def source_chunk_cache(self) -> SourceChunkCache:
        """Shared L1 RAM + L2 Redis hot-document cache."""
        return self._source_chunk_cache

    def cache_snapshot(self) -> dict[str, int]:
        """Return bounded L1 hot-document cache occupancy telemetry."""
        return self._source_chunk_cache.snapshot()

    def reranker_health_snapshot(self) -> dict[str, float | int | bool]:
        """Return bounded reranker telemetry when the adapter exposes it."""
        snapshot = getattr(self._reranker, "health_snapshot", None)
        if callable(snapshot):
            raw = snapshot()
            if isinstance(raw, dict):
                return {
                    str(key): value
                    for key, value in raw.items()
                    if isinstance(value, (bool, int, float))
                }
        return {"remote_successes": 0, "fallback_count": 0, "circuit_open": False}

    async def invalidate_space(self, space_id: str) -> None:
        """Evict hot-document cache entries and advance local corpus epoch for `space_id`."""
        await self._source_chunk_cache.invalidate_space(space_id)

    async def invalidate_source(self, space_id: str, source_id: str) -> None:
        """Evict hot-document cache entries for `source_id` inside `space_id`."""
        await self._source_chunk_cache.invalidate_source(space_id, source_id)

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

        combined_query = " ".join((query.primary_query, *query.expanded_queries))
        prefetched_source_hits: list[KnowledgeHit] = []
        hot_hits: list[KnowledgeHit] = []
        space_hot_hits: list[KnowledgeHit] = []
        if 1 <= len(distinct_sources) <= 8:
            cached_hot, missing_hot = await self._source_chunk_cache.get_hot_only(
                space_id=query.space_id,
                source_ids=distinct_sources,
            )
            if not missing_hot and cached_hot:
                if query.source_types:
                    allowed_types = set(query.source_types)
                    cached_hot = [h for h in cached_hot if h.source_type in allowed_types]
                if cached_hot:
                    hot_hits = cached_hot
                    prefetched_source_hits = hot_hits
                    if 1 <= len(distinct_sources) <= 2 and (
                        query.escalate_context
                        or _is_overview_query(combined_query)
                        or has_structural_lookup_cue(combined_query)
                    ):
                        structured_batch = self._try_structured_or_escalated(
                            hot_hits,
                            combined_query=combined_query,
                            distinct_sources=distinct_sources,
                            escalate_context=query.escalate_context,
                        )
                        if structured_batch is not None:
                            return structured_batch
                    if (
                        self._full_context_max_tokens > 0
                        and sum(estimate_tokens(h.content) for h in hot_hits)
                        <= self._full_context_max_tokens
                    ):
                        return pack_ordered_hits_within_budget(
                            hot_hits,
                            distinct_sources=distinct_sources,
                            token_budget=self._full_context_max_tokens,
                            mode="hot_full_context",
                            outline=build_document_outline(hot_hits),
                            total_candidates=len(hot_hits),
                        )

        if (
            not hot_hits
            and 1 <= len(distinct_sources) <= 2
            and isinstance(self._knowledge_store, SourceDocumentReader)
        ):
            should_read_structure = (
                query.escalate_context
                or _is_overview_query(combined_query)
                or has_structural_lookup_cue(combined_query)
            )
            if should_read_structure:
                prefetched_source_hits = await self._source_chunk_cache.get_or_fetch(
                    self._knowledge_store,
                    space_id=query.space_id,
                    source_ids=distinct_sources,
                    max_chunks=128,
                )
                structured_batch = self._try_structured_or_escalated(
                    prefetched_source_hits,
                    combined_query=combined_query,
                    distinct_sources=distinct_sources,
                    escalate_context=query.escalate_context,
                )
                if structured_batch is not None:
                    return structured_batch

        rrf_query_labels: Sequence[str] = queries
        if hot_hits:
            raw_batches = score_hot_chunks_bm25(queries, hot_hits, limit=search_limit)
        else:
            async def search_one(q_text: str) -> list[KnowledgeHit]:
                try:
                    return await execute_tool_safely(
                        self._knowledge_store.search,
                        space_id=query.space_id,
                        query=q_text,
                        limit=search_limit,
                        source_types=query.source_types,
                        source_ids=query.source_ids,
                        timeout_seconds=self._search_timeout_seconds,
                        max_retries=0,
                        tool_name="knowledge_search",
                    )
                except _RETRIEVAL_DEGRADED_ERRORS as exc:
                    _LOGGER.warning(
                        "Knowledge retrieval degraded for space=%s query=%r: %s",
                        query.space_id,
                        q_text[:120],
                        type(exc).__name__,
                    )
                    return []

            raw_batches = list(await asyncio.gather(*(search_one(q_text) for q_text in queries)))
            if is_multi_source and any(len(b) >= search_limit for b in raw_batches):
                raw_batches = await self._supplement_starved_sources(
                    raw_batches,
                    query=query,
                    primary_q=queries[0],
                    distinct_sources=distinct_sources,
                )
            if not distinct_sources:
                space_hot_hits = await self._source_chunk_cache.get_space_hot_hits(
                    space_id=query.space_id,
                    source_types=query.source_types,
                )
                if space_hot_hits:
                    hot_batches = score_hot_chunks_bm25(queries, space_hot_hits, limit=search_limit)
                    if hot_batches:
                        raw_batches.extend(hot_batches)
                        rrf_query_labels = [*queries, *queries]
        fused_candidates = _fuse_rrf(
            raw_batches,
            stratified=is_multi_source,
            query_labels=rrf_query_labels,
        )
        if not fused_candidates:
            return RetrievalBatch(passages=(), ranked_desc=(), total_candidates=0)

        if (
            not hot_hits
            and 1 <= len(distinct_sources) <= 2
            and (
                _is_overview_query(combined_query)
                or self._fits_full_context(fused_candidates, pool_limit=search_limit)
            )
        ):
            return self._build_overview_batch(
                fused_candidates,
                distinct_sources=distinct_sources,
                sub_queries=queries,
                top_k=top_k,
                min_score=min_score,
            )

        batch = await self._rerank_and_pack(
            space_id=query.space_id,
            primary_query=query.primary_query,
            combined_query=combined_query,
            sub_queries=queries,
            fused_candidates=fused_candidates,
            distinct_sources=distinct_sources,
            pool_limit=max(pool_limit, top_k * 2) if is_multi_source else pool_limit,
            top_k=top_k,
            min_score=min_score,
            hot_hits=hot_hits or space_hot_hits,
        )
        if query.escalate_context and prefetched_source_hits and batch.ranked_desc:
            expanded_batch = expand_anchors_to_sections(
                batch.ranked_desc,
                prefetched_source_hits,
                distinct_sources=distinct_sources,
                token_budget=self._self_route_max_tokens,
                total_candidates=batch.total_candidates,
            )
            if expanded_batch is not None:
                return expanded_batch
        return batch

    def _try_structured_or_escalated(
        self,
        source_hits: Sequence[KnowledgeHit],
        *,
        combined_query: str,
        distinct_sources: Sequence[str],
        escalate_context: bool,
    ) -> RetrievalBatch | None:
        if not source_hits:
            return None
        outline = build_document_outline(source_hits)

        page_range = detect_page_range_target(combined_query)
        if page_range is not None:
            start_p, end_p = page_range
            page_hits = [
                h for h in source_hits if h.page is not None and start_p <= h.page <= end_p
            ]
            if page_hits:
                return pack_ordered_hits_within_budget(
                    page_hits,
                    distinct_sources=distinct_sources,
                    token_budget=self._self_route_max_tokens,
                    mode="page_lookup",
                    outline=outline,
                    total_candidates=len(source_hits),
                )

        section_targets = detect_section_targets(combined_query, outline)
        if section_targets:
            sec_hits = [
                h
                for h in source_hits
                if any(
                    h.source_id == item.source_id
                    and item.start_chunk <= h.chunk_index <= item.end_chunk
                    for item in section_targets
                )
            ]
            if sec_hits:
                return pack_ordered_hits_within_budget(
                    sec_hits,
                    distinct_sources=distinct_sources,
                    token_budget=self._self_route_max_tokens,
                    mode="section_lookup",
                    outline=outline,
                    total_candidates=len(source_hits),
                )

        if _is_overview_query(combined_query):
            return pack_ordered_hits_within_budget(
                source_hits,
                distinct_sources=distinct_sources,
                token_budget=self._self_route_max_tokens,
                mode="overview_full",
                outline=outline,
                total_candidates=len(source_hits),
            )

        if escalate_context:
            total_doc_tokens = sum(estimate_tokens(h.content) for h in source_hits)
            if total_doc_tokens <= self._self_route_max_tokens:
                return pack_ordered_hits_within_budget(
                    source_hits,
                    distinct_sources=distinct_sources,
                    token_budget=self._self_route_max_tokens,
                    mode="full_doc_escalation",
                    outline=outline,
                    total_candidates=len(source_hits),
                )
        return None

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
            RankedPassage.from_hit(
                h.model_copy(
                    update={
                        "metadata": {
                            **h.metadata,
                            "full_context_bypass": True,
                            "evidence_role": "context",
                            "score_semantics": "retrieval_score",
                        }
                    }
                ),
                rerank_score=h.score,
            )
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
        ranked_passages = tuple(sorted(selected, key=lambda p: p.rerank_score, reverse=True))
        return RetrievalBatch(
            passages=overview_passages,
            ranked_desc=ranked_passages,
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
        hot_hits: Sequence[KnowledgeHit] = (),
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
            relative_ratio=0.0
            if len(distinct_sources) > 1
            else self._default_relative_cutoff,
            min_keep=min(top_k, 4 if top_k <= 6 else 8),
        )
        if ranked_desc and self._neighbor_window > 0 and self._neighbor_max_anchors > 0:
            expanded_desc = await expand_neighbor_windows(
                ranked_desc,
                knowledge_store=self._knowledge_store,
                space_id=space_id,
                window=self._neighbor_window,
                max_anchors=self._neighbor_max_anchors,
                max_tokens=self._neighbor_max_tokens,
                hot_hits=hot_hits,
            )
            if expanded_desc != ranked_desc:
                ranked_desc = expanded_desc
                repacked = edge_priority_reorder(ranked_desc)
        repacked = order_preserving_repack(ranked_desc, repacked)
        return RetrievalBatch(
            passages=repacked,
            ranked_desc=ranked_desc,
            total_candidates=len(fused_candidates),
        )


__all__ = ["RetrievalEngine", "filter_and_repack"]
