"""Space-scoped corpus versioning SSOT shared by API lifecycle and RAG caches."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable
from typing import Any, cast

from redis.exceptions import RedisError

from ai.shared.resilience.cache import increment_version

logger = logging.getLogger(__name__)
CORPUS_VERSION_PREFIX = "ai:rag:corpus_ver"


def corpus_version_key(space_id: str, *, prefix: str = CORPUS_VERSION_PREFIX) -> str:
    """Build the Redis key storing the active corpus version for `space_id`."""
    return f"{prefix.rstrip(':')}:{space_id.strip()}"


async def bump_corpus_version(
    redis_client: Any | None,
    space_id: str,
    *,
    prefix: str = CORPUS_VERSION_PREFIX,
) -> bool:
    """Advance the corpus version used to invalidate space-scoped RAG caches."""
    if redis_client is None or not space_id.strip():
        return False
    return await increment_version(redis_client, corpus_version_key(space_id, prefix=prefix))


async def read_corpus_version(
    redis_client: Any | None,
    space_id: str,
    *,
    prefix: str = CORPUS_VERSION_PREFIX,
) -> str | None:
    """Read the current corpus version for `space_id` (`"0"` if unset, `None` if unavailable)."""
    if redis_client is None or not space_id.strip():
        return None
    try:
        raw = redis_client.get(corpus_version_key(space_id, prefix=prefix))
        if inspect.isawaitable(raw):
            raw = await cast(Awaitable[Any], raw)
        if not raw:
            return "0"
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        logger.warning("RAG corpus version lookup failed (%s)", type(exc).__name__)
        return None


__all__ = [
    "CORPUS_VERSION_PREFIX",
    "bump_corpus_version",
    "corpus_version_key",
    "read_corpus_version",
]
