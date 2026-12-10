"""Hybrid dense + sparse RRF query helpers for `QdrantKnowledgeStore`."""

from __future__ import annotations

from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient, models

from ai.shared.persistence.sparse_bm25 import compute_sparse_vector


def build_space_filter(
    *,
    space_id: str,
    source_types: Sequence[str] = (),
    source_ids: Sequence[str] = (),
) -> models.Filter:
    """Build a Qdrant payload filter scoped to `space_id` and optional source filters."""
    must: list[models.Condition] = [
        models.FieldCondition(
            key="space_id",
            match=models.MatchValue(value=space_id),
        )
    ]
    if source_types:
        must.append(
            models.FieldCondition(
                key="source_type",
                match=models.MatchAny(any=list(source_types)),
            )
        )
    if source_ids:
        must.append(
            models.FieldCondition(
                key="source_id",
                match=models.MatchAny(any=list(source_ids)),
            )
        )
    return models.Filter(must=must)


async def run_hybrid_query(
    qdrant: AsyncQdrantClient,
    *,
    collection_name: str,
    dense_query: list[float],
    query_text: str,
    query_filter: models.Filter,
    limit: int,
) -> list[models.ScoredPoint]:
    """Execute hybrid dense+sparse RRF query when sparse terms exist, else dense-only."""
    sparse_query = compute_sparse_vector(query_text, is_query=True)
    if sparse_query.indices:
        res = await qdrant.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=max(limit * 2, 10),
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=max(limit * 2, 10),
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
    else:
        res = await qdrant.query_points(
            collection_name=collection_name,
            query=dense_query,
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
    return list(res.points)


__all__ = ["build_space_filter", "run_hybrid_query"]
