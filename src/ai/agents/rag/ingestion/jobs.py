"""Bounded background queue and Redis/in-memory job tracking for RAG document ingestion."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError

from ai.agents.rag.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
    write_spool_bytes,
)
from ai.shared.contracts.knowledge import KnowledgeDocumentInput
from ai.shared.contracts.knowledge_ports import (
    IngestDocumentRequest,
    IngestionJobRecord,
    IngestionQueueFullError,
)
from ai.shared.resilience.contracts import await_redis
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile
from ai.shared.resilience.task_tracker import BackgroundTaskTracker

logger = logging.getLogger(__name__)

_JOB_KEY_PREFIX = "ai:ingest:job:"
_MEMORY_JOB_CAPACITY = 1000


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


@runtime_checkable
class IngestionJobStore(Protocol):
    """Persistence port for ingestion job status records."""

    async def save(self, record: IngestionJobRecord) -> None:
        """Persist or update `record`."""
        ...

    async def get(self, job_id: str) -> IngestionJobRecord | None:
        """Fetch `record` by `job_id`, or `None` when absent/expired."""
        ...


class InMemoryIngestionJobStore:
    """Bounded in-memory job store for tests and Redis-free local development."""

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
    """Redis-backed job store shared across multi-worker uvicorn processes."""

    def __init__(self, redis_client: Redis, *, ttl_seconds: int = 86400) -> None:
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _key(job_id: str) -> str:
        return f"{_JOB_KEY_PREFIX}{job_id}"

    async def save(self, record: IngestionJobRecord) -> None:
        await await_redis(
            self._redis.set(
                self._key(record.job_id),
                record.model_dump_json(),
                ex=self._ttl_seconds,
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
    """Select Redis job store when configured, otherwise bounded in-memory store."""
    if redis_client is not None:
        return RedisIngestionJobStore(redis_client, ttl_seconds=ttl_seconds)
    return InMemoryIngestionJobStore()


class IngestionJobRunner:
    """Bounded async worker queue running `IngestionPipeline.ingest` off the HTTP path."""

    def __init__(
        self,
        pipeline: IngestionPipeline,
        store: IngestionJobStore,
        *,
        max_concurrency: int = 2,
        max_queue_size: int = 50,
        external_queue: RedisIngestionQueue | None = None,
        spool_dir: str = "",
        write_behind: bool = False,
        write_behind_concurrency: int | None = None,
        task_tracker: BackgroundTaskTracker | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._store = store
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._max_queue_size = max(1, max_queue_size)
        self._external_queue = external_queue
        self._spool_dir = spool_dir
        self._write_behind = write_behind
        wb_conc = (
            write_behind_concurrency
            if write_behind_concurrency is not None
            else resolve_adaptive_resource_profile().write_behind_concurrency
        )
        self._write_behind_sem = asyncio.Semaphore(max(1, wb_conc))
        self._write_behind_tasks: set[asyncio.Task[None]] = set()
        self._task_tracker = task_tracker
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def max_file_bytes(self) -> int:
        return self._pipeline.max_file_bytes

    async def _save_update(
        self,
        record: IngestionJobRecord,
        **changes: Any,
    ) -> IngestionJobRecord:
        updated = record.model_copy(update={**changes, "updated_at": _utc_now_iso()})
        await self._store.save(updated)
        return updated

    def _schedule_write_behind(self, doc: KnowledgeDocumentInput) -> None:
        async def _persist() -> None:
            async with self._write_behind_sem:
                try:
                    await self._pipeline.persist_prepared(doc)
                except (
                    RuntimeError,
                    OSError,
                    TimeoutError,
                    ValueError,
                    TypeError,
                    httpx.HTTPError,
                    RedisError,
                    ResponseHandlingException,
                    UnexpectedResponse,
                ) as exc:
                    # Background vector sync failure must not crash request path or leak task errors.
                    logger.warning(
                        "Upload write-behind to Qdrant failed for source_id=%s (%s)",
                        doc.source_id,
                        type(exc).__name__,
                    )

        task = asyncio.create_task(_persist())
        self._write_behind_tasks.add(task)
        task.add_done_callback(self._write_behind_tasks.discard)
        if self._task_tracker is not None:
            self._task_tracker.track(task)

    async def drain_write_behind(self, *, timeout_seconds: float = 5.0) -> None:
        """Await pending background Qdrant persistence tasks up to `timeout_seconds`."""
        if not self._write_behind_tasks:
            return
        pending = list(self._write_behind_tasks)
        await asyncio.wait(pending, timeout=max(0.1, timeout_seconds))

    async def _execute_job(
        self,
        queued: IngestionJobRecord,
        request: IngestDocumentRequest,
    ) -> None:
        active = queued
        async with self._semaphore:
            active = await self._save_update(active, status="running")
            if self._write_behind and type(self._pipeline) is IngestionPipeline:
                persist_vectors = not bool(request.metadata.get("ephemeral"))
                (outcome,) = await asyncio.gather(
                    self._pipeline.parse_to_hot_cache(
                        request,
                        persist_to_vector_store=persist_vectors,
                    ),
                    return_exceptions=True,
                )
                if isinstance(outcome, BaseException):
                    if not isinstance(outcome, Exception):
                        raise outcome
                    logger.warning("Ingestion job %s failed (%s)", queued.job_id, outcome)
                    await self._save_update(active, status="failed", error=str(outcome))
                    return
                ingest_res, prepared_doc = outcome
                if prepared_doc is not None:
                    self._schedule_write_behind(prepared_doc)
                await self._save_update(
                    active,
                    status="completed",
                    title=ingest_res.title,
                    pages_parsed=ingest_res.pages_parsed,
                    chunks_indexed=ingest_res.chunks_indexed,
                    error="",
                )
                return

            (outcome,) = await asyncio.gather(
                self._pipeline.ingest(request),
                return_exceptions=True,
            )
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome
                logger.warning("Ingestion job %s failed (%s)", queued.job_id, outcome)
                await self._save_update(active, status="failed", error=str(outcome))
                return
            await self._save_update(
                active,
                status="completed",
                title=outcome.title,
                pages_parsed=outcome.pages_parsed,
                chunks_indexed=outcome.chunks_indexed,
                error="",
            )

    async def enqueue(self, request: IngestDocumentRequest) -> IngestionJobRecord:
        """Accept an ingestion command into the bounded queue or raise `IngestionQueueFullError`."""
        if self._external_queue is None and len(self._tasks) >= self._max_queue_size:
            raise IngestionQueueFullError(
                f"Ingestion queue full (max_queue_size={self._max_queue_size})"
            )

        now = _utc_now_iso()
        job_id = uuid.uuid4().hex
        record = IngestionJobRecord(
            job_id=job_id,
            status="queued",
            space_id=request.space_id,
            source_type=request.source_type,
            source_id=request.source_id,
            title=request.title,
            created_at=now,
            updated_at=now,
        )
        await self._store.save(record)

        if self._external_queue is not None:
            spool_path: str | None = None
            if request.raw_bytes is not None:
                spool_path = await asyncio.to_thread(
                    write_spool_bytes,
                    self._spool_dir,
                    job_id,
                    request.raw_bytes,
                )
            await self._external_queue.enqueue(
                QueuedIngestionPayload(
                    job_id=job_id,
                    space_id=request.space_id,
                    source_type=request.source_type,
                    source_id=request.source_id,
                    title=request.title,
                    filename=request.filename,
                    mime_type=request.mime_type,
                    content=request.content,
                    url=request.url,
                    spool_path=spool_path,
                    metadata=dict(request.metadata),
                )
            )
            return record

        task = asyncio.create_task(self._execute_job(record, request))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return record

    async def get_job(self, job_id: str) -> IngestionJobRecord | None:
        """Return the latest status snapshot for `job_id`, or `None` if unknown."""
        return await self._store.get(job_id)

    def snapshot(self) -> dict[str, int]:
        """Return active background job count and bounded queue capacity."""
        return {
            "active_jobs": len(self._tasks),
            "max_queue_size": self._max_queue_size,
        }

    async def aclose(self) -> None:
        """Flush write-behind persistence briefly, then cancel remaining tasks during shutdown."""
        await self.drain_write_behind(timeout_seconds=5.0)
        pending = [*self._tasks, *self._write_behind_tasks]
        if not pending:
            return
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
