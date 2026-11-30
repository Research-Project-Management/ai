"""In-memory and Redis implementations of `RunAuditStore`."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import OrderedDict
from typing import Any

from redis.exceptions import RedisError

from ai.shared.contracts.audit import ModelCallRecord, RunAuditStore
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)


class MemoryAuditStore:
    """Bounded in-memory audit store isolated by `(space_id, trace_id)`."""

    def __init__(self, *, max_traces: int = 200, max_calls_per_trace: int = 20) -> None:
        if max_traces < 1 or max_calls_per_trace < 1:
            raise ValueError("max_traces and max_calls_per_trace must be >= 1")
        self._max_traces = max_traces
        self._max_calls = max_calls_per_trace
        self._traces: OrderedDict[tuple[str, str], list[ModelCallRecord]] = OrderedDict()
        self._lock = asyncio.Lock()

    async def record(self, entry: ModelCallRecord) -> None:
        key = (entry.space_id, entry.trace_id)
        async with self._lock:
            bucket = self._traces.get(key)
            if bucket is None:
                bucket = []
                self._traces[key] = bucket
            if len(bucket) < self._max_calls:
                bucket.append(entry)
            self._traces.move_to_end(key)
            while len(self._traces) > self._max_traces:
                self._traces.popitem(last=False)

    async def list_by_trace(self, space_id: str, trace_id: str) -> list[ModelCallRecord]:
        async with self._lock:
            return list(self._traces.get((space_id, trace_id)) or ())


class RedisAuditStore:
    """Redis-backed audit store with automatic TTL expiry and fail-soft writes."""

    def __init__(
        self,
        redis_client: Any,
        *,
        ttl_seconds: int = 1800,
        max_calls_per_trace: int = 20,
        key_prefix: str = "ai:audit",
    ) -> None:
        if ttl_seconds < 60:
            raise ValueError("ttl_seconds must be >= 60")
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._max_calls = max_calls_per_trace
        self._key_prefix = key_prefix

    def _key(self, space_id: str, trace_id: str) -> str:
        return f"{self._key_prefix}:{space_id}:{trace_id}"

    async def record(self, entry: ModelCallRecord) -> None:
        key = self._key(entry.space_id, entry.trace_id)
        payload = entry.model_dump_json()
        try:
            await await_redis(self._redis.rpush(key, payload))
            await await_redis(self._redis.ltrim(key, 0, self._max_calls - 1))
            await await_redis(self._redis.expire(key, self._ttl_seconds))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis audit record failed: %s", type(exc).__name__)

    async def list_by_trace(self, space_id: str, trace_id: str) -> list[ModelCallRecord]:
        key = self._key(space_id, trace_id)
        try:
            raw_items = await await_redis(self._redis.lrange(key, 0, self._max_calls - 1))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis audit list failed: %s", type(exc).__name__)
            return []

        records: list[ModelCallRecord] = []
        for raw in raw_items or ():
            text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            try:
                records.append(ModelCallRecord.model_validate(json.loads(text)))
            except (ValueError, TypeError):
                # Skip corrupted audit entries rather than failing trace inspection.
                continue
        return records


def create_audit_store(
    redis_client: Any | None = None,
    *,
    ttl_seconds: int = 1800,
) -> RunAuditStore:
    """Select RedisAuditStore when Redis is configured, otherwise MemoryAuditStore."""
    if redis_client is not None:
        return RedisAuditStore(redis_client, ttl_seconds=ttl_seconds)
    return MemoryAuditStore()
