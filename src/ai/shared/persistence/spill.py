"""In-memory and Redis implementations of SpillStore."""

from __future__ import annotations

import logging
import secrets
from collections import OrderedDict
from typing import Any

from redis.exceptions import RedisError

from ai.shared.contracts.hooks import SpillStore
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)


def _new_spill_id() -> str:
    return f"sp_{secrets.token_hex(8)}"


def _redis_key(space_id: str, spill_id: str) -> str:
    return f"spill:{space_id}:{spill_id}"


class MemorySpillStore(SpillStore):
    """Bounded in-memory SpillStore isolated by space_id."""

    def __init__(self, *, max_entries: int = 256) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries = max_entries
        self._entries: OrderedDict[tuple[str, str], str] = OrderedDict()

    async def save_text(self, *, space_id: str, tool: str, text: str) -> str:
        del tool
        spill_id = _new_spill_id()
        key = (space_id, spill_id)
        self._entries[key] = text
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return spill_id

    async def read_slice(
        self,
        *,
        space_id: str,
        spill_id: str,
        offset: int = 0,
        limit: int = 4000,
    ) -> str | None:
        raw = self._entries.get((space_id, spill_id))
        if raw is None:
            return None
        start = max(0, offset)
        end = start + max(1, limit)
        return raw[start:end]


class RedisSpillStore(SpillStore):
    """Redis-backed SpillStore with TTL expiry, `await_redis`, and fail-soft reads."""

    def __init__(self, redis_client: Any, *, ttl_seconds: int = 1800) -> None:
        if ttl_seconds < 60:
            raise ValueError("ttl_seconds must be >= 60")
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds

    async def save_text(self, *, space_id: str, tool: str, text: str) -> str:
        del tool
        spill_id = _new_spill_id()
        try:
            await await_redis(
                self._redis.set(_redis_key(space_id, spill_id), text, ex=self._ttl_seconds)
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("RedisSpillStore.save_text failed: %s", type(exc).__name__)
            raise
        return spill_id

    async def read_slice(
        self,
        *,
        space_id: str,
        spill_id: str,
        offset: int = 0,
        limit: int = 4000,
    ) -> str | None:
        try:
            raw = await await_redis(self._redis.get(_redis_key(space_id, spill_id)))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("RedisSpillStore.read_slice failed: %s", type(exc).__name__)
            return None
        if raw is None:
            return None
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        start = max(0, offset)
        end = start + max(1, limit)
        return text[start:end]


def create_spill_store(redis_client: Any | None = None, *, ttl_seconds: int = 1800) -> SpillStore:
    """Return RedisSpillStore when Redis is available, otherwise MemorySpillStore."""
    if redis_client is not None:
        return RedisSpillStore(redis_client, ttl_seconds=ttl_seconds)
    return MemorySpillStore()
