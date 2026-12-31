"""Direct/structured reading and full-context bypass strategies for RetrievalEngine."""

from __future__ import annotations

from collections.abc import Sequence

from ai.agents.rag.capabilities.retrieval.contracts import (
    RankedPassage,
    RetrievalBatch,
)
from ai.agents.rag.capabilities.retrieval.coverage_matrix import (
    select_quota_stratified_passages,
)
from ai.agents.rag.capabilities.retrieval.structure_reader import (
    build_document_outline,
    detect_page_range_target,
    detect_section_targets,
    pack_ordered_hits_within_budget,
)
from ai.agents.rag.capabilities.retrieval.temporal import _is_overview_query
from ai.shared.contracts.history.session import estimate_tokens
from ai.shared.contracts.knowledge import KnowledgeHit


def try_structured_or_escalated(
    source_hits: Sequence[KnowledgeHit],
    *,
    combined_query: str,
    distinct_sources: Sequence[str],
    escalate_context: bool,
    self_route_max_tokens: int,
) -> RetrievalBatch | None:
    """Attempt page-lookup, section-lookup, overview-full, or full-doc escalation."""
    if not source_hits:
        return None
    outline = build_document_outline(source_hits)

    page_range = detect_page_range_target(combined_query)
    if page_range is not None:
        start_p, end_p = page_range
        page_hits = [h for h in source_hits if h.page is not None and start_p <= h.page <= end_p]
        if page_hits:
            return pack_ordered_hits_within_budget(
                page_hits,
                distinct_sources=distinct_sources,
                token_budget=self_route_max_tokens,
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
                token_budget=self_route_max_tokens,
                mode="section_lookup",
                outline=outline,
                total_candidates=len(source_hits),
            )

    if _is_overview_query(combined_query):
        return pack_ordered_hits_within_budget(
            source_hits,
            distinct_sources=distinct_sources,
            token_budget=self_route_max_tokens,
            mode="overview_full",
            outline=outline,
            total_candidates=len(source_hits),
        )

    if escalate_context:
        total_doc_tokens = sum(estimate_tokens(h.content) for h in source_hits)
        if total_doc_tokens <= self_route_max_tokens:
            return pack_ordered_hits_within_budget(
                source_hits,
                distinct_sources=distinct_sources,
                token_budget=self_route_max_tokens,
                mode="full_doc_escalation",
                outline=outline,
                total_candidates=len(source_hits),
            )
    return None


def fits_full_context(
    fused_candidates: Sequence[KnowledgeHit],
    *,
    pool_limit: int,
    full_context_max_tokens: int,
) -> bool:
    """Return True when 1-2 short scoped docs fit intact within `full_context_max_tokens`."""
    if full_context_max_tokens <= 0 or len(fused_candidates) >= pool_limit:
        return False
    total_tokens = 0
    for hit in fused_candidates:
        total_tokens += estimate_tokens(hit.content)
        if total_tokens > full_context_max_tokens:
            return False
    return True


def build_overview_batch(
    fused_candidates: Sequence[KnowledgeHit],
    *,
    distinct_sources: Sequence[str],
    sub_queries: Sequence[str],
    top_k: int,
    min_score: float,
    max_multi_doc_top_k: int,
    min_chunks_per_scoped_doc: int,
) -> RetrievalBatch:
    """Build an ordered overview batch bypassing cross-encoder reranking."""
    overview_limit = max(top_k, max_multi_doc_top_k)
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
            min_chunks_per_scoped_doc=min_chunks_per_scoped_doc,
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
