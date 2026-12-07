"""Tool result TTL cache adapters (In-Memory & Redis) for idempotent read tools."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable
from typing import Any, cast

from redis.asyncio import Redis
from redis.exceptions import RedisError

from ai.shared.resilience.contracts import ToolCache, await_redis

logger = logging.getLogger(__name__)
CORPUS_VERSION_KEY_PREFIX = "ai:rag:corpus_ver"


async def bump_space_corpus_version(
    redis_client: Any | None,
    space_id: str,
    *,
    key_prefix: str = CORPUS_VERSION_KEY_PREFIX,
) -> bool:
    """Atomically increment the space RAG corpus epoch so stale L2 answers miss immediately."""
    if redis_client is None or not space_id.strip():
        return False
    key = f"{key_prefix.rstrip(':')}:{space_id.strip()}"
    try:
        res = redis_client.incr(key)
        if inspect.isawaitable(res):
            await cast(Awaitable[Any], res)
        return True
    except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        logger.warning("RAG corpus version bump skipped (%s)", type(exc).__name__)
        return False


def build_cache_key(namespace: str, payload: dict[str, Any]) -> str:
    """Build a deterministic SHA-256 cache key from a namespace and argument dictionary."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    clean_ns = namespace.strip().strip(":")
    return f"{clean_ns}:{digest}" if clean_ns else digest


class InMemoryToolCache:
    """Async-safe in-memory TTL cache with bounded capacity for local dev & tests."""

    def __init__(self, *, max_entries: int = 512) -> None:
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Any | None:
        now = time.monotonic()
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    async def set(self, key: str, value: Any, *, ttl_seconds: int = 300) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + ttl_seconds
        async with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            else:
                while len(self._store) >= self._max_entries:
                    self._store.popitem(last=False)
            self._store[key] = (expires_at, value)

    async def delete(self, key: str) -> None:
        async with self._lock:
            self._store.pop(key, None)


class RedisToolCache:
    """Fail-open Redis TTL cache adapter storing JSON-serialized tool outputs."""

    def __init__(
        self,
        redis: Redis,
        *,
        key_prefix: str = "flux:toolcache:",
    ) -> None:
        self._redis = redis
        self._prefix = key_prefix

    def _prefixed(self, key: str) -> str:
        return f"{self._prefix}{key}"

    async def get(self, key: str) -> Any | None:
        try:
            raw = await await_redis(self._redis.get(self._prefixed(key)))
            if raw is None:
                return None
            return json.loads(raw)
        except (RedisError, TypeError, ValueError) as exc:
            logger.warning("RedisToolCache.get failed (fail-open) for %s: %s", key, exc)
            return None

    async def set(self, key: str, value: Any, *, ttl_seconds: int = 300) -> None:
        if ttl_seconds <= 0:
            return
        try:
            serialized = json.dumps(value, default=str)
            await await_redis(self._redis.set(self._prefixed(key), serialized, ex=ttl_seconds))
        except (RedisError, TypeError, ValueError) as exc:
            logger.warning("RedisToolCache.set failed (fail-open) for %s: %s", key, exc)

    async def delete(self, key: str) -> None:
        try:
            await await_redis(self._redis.delete(self._prefixed(key)))
        except RedisError as exc:
            logger.warning("RedisToolCache.delete failed (fail-open) for %s: %s", key, exc)


def create_tool_cache(
    redis: Redis | None,
    *,
    key_prefix: str = "flux:toolcache:",
    max_memory_entries: int = 512,
) -> ToolCache:
    """Instantiate RedisToolCache when Redis is configured, falling back to InMemoryToolCache."""
    if redis is not None:
        return RedisToolCache(redis, key_prefix=key_prefix)
    return InMemoryToolCache(max_entries=max_memory_entries)
