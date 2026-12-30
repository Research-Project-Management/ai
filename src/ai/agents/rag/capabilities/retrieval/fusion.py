"""Reciprocal Rank Fusion (RRF), multi-doc top-k scaling, and quota-preserving rerank pool."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Final

from ai.shared.contracts.knowledge import KnowledgeHit

_MIN_CHUNKS_PER_SCOPED_DOC: Final[int] = 2
_MAX_MULTI_DOC_TOP_K: Final[int] = 16  # 16 * 384 ~= 6,144 tokens context budget
_SOURCE_COMPARISON_CUES: Final[tuple[str, ...]] = (
    "so sánh",
    "đối chiếu",
    "khác nhau",
    "xung đột",
    "mâu thuẫn",
    "ghi đè",
    "compare",
    "comparison",
    "conflict",
    "override",
    "reconcile",
    "versus",
)


def _deduplicate_queries(primary: str, expanded: Sequence[str], *, limit: int = 4) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in (primary, *expanded):
        cleaned = candidate.strip()
        lowered = cleaned.lower()
        if cleaned and lowered not in seen:
            seen.add(lowered)
            ordered.append(cleaned)
            if len(ordered) >= limit:
                break
    return ordered


def _is_source_comparison_query(query: str) -> bool:
    """Detect questions that require evidence from more than one source."""
    normalized = " ".join(query.casefold().split())
    return any(cue in normalized for cue in _SOURCE_COMPARISON_CUES)


def _infer_source_diversity_ids(
    candidates: Sequence[KnowledgeHit],
    *,
    query: str,
    max_sources: int = 4,
) -> tuple[str, ...]:
    """Return leading source IDs for comparison queries without explicit source scope."""
    if max_sources <= 1 or not _is_source_comparison_query(query):
        return ()
    first_seen: dict[str, int] = {}
    source_hits: dict[str, list[KnowledgeHit]] = {}
    for hit in candidates:
        source_id = hit.source_id.strip()
        if not source_id:
            continue
        first_seen.setdefault(source_id, len(first_seen))
        source_hits.setdefault(source_id, []).append(hit)
    if len(source_hits) <= 1:
        return ()

    query_terms = {
        term
        for term in re.findall(r"[\w-]+", query.casefold())
        if len(term) >= 3
        and term
        not in {"các", "của", "cho", "được", "không", "nội", "tại", "the", "why"}
    }

    def source_rank(source_id: str) -> tuple[int, float, int]:
        hits = source_hits[source_id]
        source_text = " ".join(
            f"{hit.source_id} {hit.title} {hit.content}" for hit in hits
        ).casefold()
        lexical_overlap = sum(term in source_text for term in query_terms)
        best_score = max((float(hit.score) for hit in hits), default=0.0)
        return (-lexical_overlap, -best_score, first_seen[source_id])

    ordered = sorted(source_hits, key=source_rank)[:max_sources]
    return tuple(ordered) if len(ordered) > 1 else ()


def _fuse_rrf(
    result_lists: Sequence[list[KnowledgeHit]],
    *,
    k: int = 60,
    stratified: bool = False,
    query_labels: Sequence[str] = (),
) -> list[KnowledgeHit]:
    """Fuse multi-query hit lists via global or source-stratified Reciprocal Rank Fusion."""
    scores: dict[tuple[str, str, int], float] = {}
    best_hit: dict[tuple[str, str, int], KnowledgeHit] = {}
    best_query: dict[tuple[str, str, int], tuple[tuple[int, int], str]] = {}
    track_queries = len(query_labels) > 1

    for q_idx, hits in enumerate(result_lists):
        within_source_counts: dict[str, int] = {}
        q_label = query_labels[q_idx] if track_queries and q_idx < len(query_labels) else ""
        for global_rank, hit in enumerate(hits, start=1):
            within_source_rank = within_source_counts.get(hit.source_id, 0) + 1
            within_source_counts[hit.source_id] = within_source_rank
            key = (hit.source_type, hit.source_id, hit.chunk_index)
            increment = (
                (0.5 / (k + global_rank)) + (0.5 / (k + within_source_rank))
                if stratified
                else (1.0 / (k + global_rank))
            )
            scores[key] = scores.get(key, 0.0) + increment
            if key not in best_hit or hit.score > best_hit[key].score:
                best_hit[key] = hit
            if q_label:
                rank_pair = (within_source_rank, global_rank)
                prev_best = best_query.get(key)
                if prev_best is None or rank_pair < prev_best[0]:
                    best_query[key] = (rank_pair, q_label)

    merged: list[KnowledgeHit] = []
    for key, rrf_score in sorted(scores.items(), key=lambda pair: pair[1], reverse=True):
        hit = best_hit[key]
        updates: dict[str, Any] = {"score": round(rrf_score, 6)}
        if key in best_query and "matched_query" not in hit.metadata:
            updates["metadata"] = {**hit.metadata, "matched_query": best_query[key][1]}
        merged.append(hit.model_copy(update=updates))
    return merged


def _compute_effective_top_k(
    base_top_k: int,
    scoped_doc_count: int,
    *,
    min_chunks_per_scoped_doc: int = _MIN_CHUNKS_PER_SCOPED_DOC,
    max_multi_doc_top_k: int = _MAX_MULTI_DOC_TOP_K,
) -> int:
    """Scale top_k across multiple scoped documents while bounding context token budget."""
    if scoped_doc_count <= 1:
        return base_top_k
    return min(
        max(base_top_k, scoped_doc_count * min_chunks_per_scoped_doc),
        max_multi_doc_top_k,
    )


def _select_rerank_pool(
    fused_candidates: Sequence[KnowledgeHit],
    distinct_sources: Sequence[str],
    *,
    pool_limit: int,
    min_chunks_per_scoped_doc: int,
) -> list[KnowledgeHit]:
    """Ensure every represented scoped source keeps quota slots inside `pool_limit`."""
    if len(distinct_sources) <= 1 or len(fused_candidates) <= pool_limit:
        return list(fused_candidates[:pool_limit])

    quota = max(2, min_chunks_per_scoped_doc) if len(distinct_sources) <= 8 else 1
    by_source: dict[str, list[KnowledgeHit]] = {src: [] for src in distinct_sources}
    for hit in fused_candidates:
        if hit.source_id in by_source and len(by_source[hit.source_id]) < quota:
            by_source[hit.source_id].append(hit)

    selected: list[KnowledgeHit] = []
    seen_keys: set[tuple[str, str, int]] = set()
    for round_idx in range(quota):
        for src in distinct_sources:
            src_hits = by_source[src]
            if round_idx < len(src_hits):
                hit = src_hits[round_idx]
                key = (hit.source_type, hit.source_id, hit.chunk_index)
                if key not in seen_keys:
                    seen_keys.add(key)
                    selected.append(hit)
                    if len(selected) >= pool_limit:
                        return selected

    for hit in fused_candidates:
        if len(selected) >= pool_limit:
            break
        key = (hit.source_type, hit.source_id, hit.chunk_index)
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(hit)
    selected.sort(key=lambda item: item.score, reverse=True)
    return selected


__all__ = [
    "_MAX_MULTI_DOC_TOP_K",
    "_MIN_CHUNKS_PER_SCOPED_DOC",
    "_compute_effective_top_k",
    "_deduplicate_queries",
    "_infer_source_diversity_ids",
    "_is_source_comparison_query",
    "_fuse_rrf",
    "_select_rerank_pool",
]
