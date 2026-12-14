"""RAG-specific Redis versioning primitives."""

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
    return f"{prefix.rstrip(':')}:{space_id.strip()}"


async def bump_corpus_version(
    redis_client: Any | None,
    space_id: str,
    *,
    prefix: str = CORPUS_VERSION_PREFIX,
) -> bool:
    if redis_client is None or not space_id.strip():
        return False
    return await increment_version(redis_client, corpus_version_key(space_id, prefix=prefix))


async def read_corpus_version(
    redis_client: Any | None,
    space_id: str,
    *,
    prefix: str = CORPUS_VERSION_PREFIX,
) -> str | None:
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
