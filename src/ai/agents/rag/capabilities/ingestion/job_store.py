"""Persistence ports and implementations for ingestion job status."""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Protocol, runtime_checkable

from pydantic import ValidationError
from redis.asyncio import Redis

from ai.shared.contracts.knowledge_ports import IngestionJobRecord
from ai.shared.resilience.contracts import await_redis

logger = logging.getLogger(__name__)
_JOB_KEY_PREFIX = "ai:ingest:job:"
_MEMORY_JOB_CAPACITY = 1000


@runtime_checkable
class IngestionJobStore(Protocol):
    async def save(self, record: IngestionJobRecord) -> None: ...

    async def get(self, job_id: str) -> IngestionJobRecord | None: ...


class InMemoryIngestionJobStore:
    def __init__(self, *, capacity: int = _MEMORY_JOB_CAPACITY) -> None:
        self._capacity = capacity
        self._records: OrderedDict[str, IngestionJobRecord] = OrderedDict()

    async def save(self, record: IngestionJobRecord) -> None:
        self._records[record.job_id] = record
        self._records.move_to_end(record.job_id)
        if len(self._records) > self._capacity:
            self._records.popitem(last=False)

    async def get(self, job_id: str) -> IngestionJobRecord | None:
        return self._records.get(job_id)


class RedisIngestionJobStore:
    def __init__(self, redis_client: Redis, *, ttl_seconds: int = 86400) -> None:
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _key(job_id: str) -> str:
        return f"{_JOB_KEY_PREFIX}{job_id}"

    async def save(self, record: IngestionJobRecord) -> None:
        await await_redis(
            self._redis.set(
                self._key(record.job_id), record.model_dump_json(), ex=self._ttl_seconds
            )
        )

    async def get(self, job_id: str) -> IngestionJobRecord | None:
        raw = await await_redis(self._redis.get(self._key(job_id)))
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            return IngestionJobRecord.model_validate_json(raw)
        except (ValidationError, ValueError) as exc:
            logger.warning("Failed decoding ingestion job %s from Redis (%s)", job_id, exc)
            return None


def build_ingestion_job_store(
    redis_client: Redis | None,
    *,
    ttl_seconds: int = 86400,
) -> IngestionJobStore:
    if redis_client is not None:
        return RedisIngestionJobStore(redis_client, ttl_seconds=ttl_seconds)
    return InMemoryIngestionJobStore()
