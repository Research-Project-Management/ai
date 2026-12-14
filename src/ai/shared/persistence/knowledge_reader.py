"""Qdrant chunk-reading and payload mapping helpers for `QdrantKnowledgeStore`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from ai.shared.contracts.knowledge import KnowledgeHit

BI_TEMPORAL_FIELDS = (
    "valid_from",
    "valid_to",
    "recorded_at",
    "lifecycle_status",
    "supersedes_source_id",
)


def payload_to_hit(payload: Mapping[str, Any], *, score: float) -> KnowledgeHit:
    """Convert a raw Qdrant point payload into a `KnowledgeHit` contract."""
    raw_meta = payload.get("metadata")
    hit_meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    for field_name in (
        *BI_TEMPORAL_FIELDS,
        "ingestion_version",
        "source_revision",
        "content_hash",
    ):
        if field_name in payload:
            hit_meta[field_name] = payload[field_name]
    raw_page = payload.get("page")
    page = int(raw_page) if isinstance(raw_page, int) and not isinstance(raw_page, bool) else None
    raw_url = payload.get("url")
    url = str(raw_url) if isinstance(raw_url, str) else None
    return KnowledgeHit(
        source_id=str(payload.get("source_id", "")),
        source_type=str(payload.get("source_type", "")),
        title=str(payload.get("title", "")),
        content=str(payload.get("content", "")),
        score=score,
        chunk_index=int(payload.get("chunk_index", 0)),
        page=page,
        url=url,
        metadata=hit_meta,
    )


async def fetch_neighbor_chunks(
    qdrant_client: AsyncQdrantClient,
    *,
    collection_name: str,
    ensure_collection: Callable[[], Awaitable[None]],
    space_id: str,
    requests: Sequence[tuple[str, str, tuple[int, ...]]],
) -> list[KnowledgeHit]:
    """Fetch requested `(source_type, source_id, chunk_indices)` neighbor chunks in one roundtrip."""
    clean_space = space_id.strip()
    if not clean_space or not requests:
        return []

    grouped: dict[tuple[str, str], set[int]] = {}
    for source_type, source_id, indices in requests:
        st = source_type.strip()
        sid = source_id.strip()
        valid = [idx for idx in indices if idx >= 0]
        if st and sid and valid:
            grouped.setdefault((st, sid), set()).update(valid)
    if not grouped:
        return []

    await ensure_collection()
    should_clauses: list[models.Condition] = [
        models.Filter(
            must=[
                models.FieldCondition(key="source_type", match=models.MatchValue(value=st)),
                models.FieldCondition(key="source_id", match=models.MatchValue(value=sid)),
                models.FieldCondition(
                    key="chunk_index", match=models.MatchAny(any=sorted(idx_set))
                ),
            ]
        )
        for (st, sid), idx_set in grouped.items()
    ]
    total_requested = sum(len(v) for v in grouped.values())
    records, _ = await qdrant_client.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(key="space_id", match=models.MatchValue(value=clean_space))
            ],
            should=should_clauses,
        ),
        limit=max(1, min(total_requested + 4, 128)),
        with_payload=True,
        with_vectors=False,
    )
    hits = [payload_to_hit(rec.payload or {}, score=0.0) for rec in records]
    hits.sort(key=lambda h: (h.source_type, h.source_id, h.chunk_index))
    return hits


async def fetch_source_chunks(
    qdrant_client: AsyncQdrantClient,
    *,
    collection_name: str,
    ensure_collection: Callable[[], Awaitable[None]],
    space_id: str,
    source_ids: Sequence[str],
    max_chunks: int = 128,
) -> list[KnowledgeHit]:
    """Fetch indexed chunks for `source_ids` inside `space_id` ordered by `(source_id, chunk_index)`."""
    clean_space = space_id.strip()
    clean_sources = tuple(dict.fromkeys(s.strip() for s in source_ids if s.strip()))
    if not clean_space or not clean_sources or max_chunks <= 0:
        return []

    await ensure_collection()
    per_source_limit = max(1, min(max_chunks, 128))

    async def _scroll_one(sid: str) -> list[KnowledgeHit]:
        records, _ = await qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="space_id", match=models.MatchValue(value=clean_space)
                    ),
                    models.FieldCondition(key="source_id", match=models.MatchValue(value=sid)),
                    models.FieldCondition(
                        key="chunk_index", range=models.Range(gte=0, lt=per_source_limit)
                    ),
                ]
            ),
            limit=per_source_limit + 4,
            with_payload=True,
            with_vectors=False,
        )
        return [payload_to_hit(rec.payload or {}, score=0.0) for rec in records]

    batches = await asyncio.gather(*(_scroll_one(sid) for sid in clean_sources))
    source_rank = {sid: idx for idx, sid in enumerate(clean_sources)}
    combined = [hit for batch in batches for hit in batch]
    combined.sort(key=lambda h: (source_rank.get(h.source_id, len(clean_sources)), h.chunk_index))
    return combined
