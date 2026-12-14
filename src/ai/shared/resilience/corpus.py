"""Space-scoped corpus versioning shared by API lifecycle paths."""

from __future__ import annotations

from typing import Any

from ai.shared.resilience.cache import increment_version

_CORPUS_VERSION_PREFIX = "ai:rag:corpus_ver"


async def bump_corpus_version(redis_client: Any | None, space_id: str) -> bool:
    """Advance the corpus version used to invalidate space-scoped RAG caches."""
    if redis_client is None or not space_id.strip():
        return False
    return await increment_version(redis_client, f"{_CORPUS_VERSION_PREFIX}:{space_id.strip()}")


__all__ = ["bump_corpus_version"]
