"""Bounded background runner for ingestion commands."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.exceptions import RedisError

from ai.agents.rag.capabilities.ingestion.job_store import IngestionJobStore
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.ingestion.queue import (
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
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile
from ai.shared.resilience.task_tracker import BackgroundTaskTracker

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class IngestionJobRunner:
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
            write_behind_concurrency or resolve_adaptive_resource_profile().write_behind_concurrency
        )
        self._write_behind_sem = asyncio.Semaphore(max(1, wb_conc))
        self._write_behind_tasks: set[asyncio.Task[None]] = set()
        self._task_tracker = task_tracker
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def max_file_bytes(self) -> int:
        return self._pipeline.max_file_bytes

    async def _save_update(self, record: IngestionJobRecord, **changes: Any) -> IngestionJobRecord:
        updated = record.model_copy(update={**changes, "updated_at": _utc_now_iso()})
        await self._store.save(updated)
        return updated

    def _schedule_write_behind(self, doc: KnowledgeDocumentInput) -> None:
        async def persist() -> None:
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
                    logger.warning(
                        "Upload write-behind failed for source_id=%s (%s)",
                        doc.source_id,
                        type(exc).__name__,
                    )

        task = asyncio.create_task(persist())
        self._write_behind_tasks.add(task)
        task.add_done_callback(self._write_behind_tasks.discard)
        if self._task_tracker is not None:
            self._task_tracker.track(task)

    async def drain_write_behind(self, *, timeout_seconds: float = 5.0) -> None:
        if self._write_behind_tasks:
            await asyncio.wait(list(self._write_behind_tasks), timeout=max(0.1, timeout_seconds))

    async def _execute_job(
        self, queued: IngestionJobRecord, request: IngestDocumentRequest
    ) -> None:
        async with self._semaphore:
            active = await self._save_update(queued, status="running")
            if self._write_behind and type(self._pipeline) is IngestionPipeline:
                persist_vectors = not bool(request.metadata.get("ephemeral"))
                (outcome,) = await asyncio.gather(
                    self._pipeline.parse_to_hot_cache(
                        request, persist_to_vector_store=persist_vectors
                    ),
                    return_exceptions=True,
                )
                if isinstance(outcome, BaseException):
                    if not isinstance(outcome, Exception):
                        raise outcome
                    await self._save_update(active, status="failed", error=str(outcome))
                    return
                ingest_result, prepared_doc = outcome
                if prepared_doc is not None:
                    self._schedule_write_behind(prepared_doc)
            else:
                (outcome,) = await asyncio.gather(
                    self._pipeline.ingest(request), return_exceptions=True
                )
                if isinstance(outcome, BaseException):
                    if not isinstance(outcome, Exception):
                        raise outcome
                    await self._save_update(active, status="failed", error=str(outcome))
                    return
                ingest_result = outcome
            await self._save_update(
                active,
                status="completed",
                title=ingest_result.title,
                pages_parsed=ingest_result.pages_parsed,
                chunks_indexed=ingest_result.chunks_indexed,
                error="",
            )

    async def enqueue(self, request: IngestDocumentRequest) -> IngestionJobRecord:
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
            spool_path = None
            if request.raw_bytes is not None:
                spool_path = await asyncio.to_thread(
                    write_spool_bytes, self._spool_dir, job_id, request.raw_bytes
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
        return await self._store.get(job_id)

    def snapshot(self) -> dict[str, int]:
        return {"active_jobs": len(self._tasks), "max_queue_size": self._max_queue_size}

    async def aclose(self) -> None:
        await self.drain_write_behind(timeout_seconds=5.0)
        pending = [*self._tasks, *self._write_behind_tasks]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
