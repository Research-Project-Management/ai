"""Snapshot identity queries for the Qdrant knowledge store."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from qdrant_client import AsyncQdrantClient, models


async def has_source_snapshot(
    qdrant: AsyncQdrantClient,
    *,
    collection_name: str,
    ensure_collection: Callable[[], Awaitable[None]],
    space_id: str,
    source_id: str,
    source_revision: str | None = None,
    content_hash: str | None = None,
) -> bool:
    """Return whether an indexed source matches the requested immutable snapshot."""
    clean_revision = source_revision.strip() if source_revision else ""
    clean_hash = content_hash.strip() if content_hash else ""
    if not clean_revision and not clean_hash:
        return False
    await ensure_collection()
    conditions: list[models.Condition] = [
        models.FieldCondition(key="space_id", match=models.MatchValue(value=space_id)),
        models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
    ]
    if clean_revision:
        conditions.append(
            models.FieldCondition(
                key="source_revision", match=models.MatchValue(value=clean_revision)
            )
        )
    if clean_hash:
        conditions.append(
            models.FieldCondition(key="content_hash", match=models.MatchValue(value=clean_hash))
        )
    result = await qdrant.count(
        collection_name=collection_name,
        count_filter=models.Filter(must=conditions),
        exact=False,
    )
    return result.count > 0


__all__ = ["has_source_snapshot"]
