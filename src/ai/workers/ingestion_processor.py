"""Ingestion queue message processing, delivery tracking, DLQ, and heartbeats."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, cast

import httpx
from redis.exceptions import RedisError

from ai.agents.rag.capabilities.ingestion.job_store import RedisIngestionJobStore
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
    cleanup_spool_file,
    read_spool_bytes,
)
from ai.shared.contracts.knowledge_ports import (
    IngestDocumentRequest,
    IngestionJobRecord,
)
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)

MAX_DELIVERY_ATTEMPTS = 5
ATTEMPT_TTL_SECONDS = 86_400
HEARTBEAT_INTERVAL_SECONDS = 30.0


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


async def resolve_delivery_attempts(
    queue: Any,
    *,
    message_id: str,
    job_id: str,
) -> int:
    """Resolve 1-based delivery count via Redis `XPENDING` with bounded retry-counter fallback."""
    redis_client = getattr(queue, "_redis", None)
    stream_key = getattr(queue, "stream_key", None)
    group_name = getattr(queue, "group_name", None)
    if redis_client is not None:
        xpending_fn = getattr(redis_client, "xpending_range", None)
        if callable(xpending_fn) and isinstance(stream_key, str) and isinstance(group_name, str):
            rows: Any = None
            try:
                rows = await await_redis(
                    xpending_fn(
                        name=stream_key,
                        groupname=group_name,
                        min=message_id,
                        max=message_id,
                        count=1,
                    )
                )
            except (RedisError, OSError, TimeoutError, ValueError, TypeError):
                # Fall back to retry counter key when XPENDING is unavailable.
                rows = None
            if isinstance(rows, list) and rows:
                first = rows[0]
                if isinstance(first, dict) and "times_delivered" in first:
                    return max(1, int(first["times_delivered"]))
                if isinstance(first, (list, tuple)) and len(first) >= 4:
                    return max(1, int(first[3]))

        incr_fn = getattr(redis_client, "incr", None)
        expire_fn = getattr(redis_client, "expire", None)
        if callable(incr_fn):
            try:
                attempt_key = f"ai:ingest:attempts:{job_id}"
                raw_count: Any = await await_redis(incr_fn(attempt_key))
                count = int(raw_count)
                if callable(expire_fn):
                    await await_redis(expire_fn(attempt_key, ATTEMPT_TTL_SECONDS))
                return max(1, count)
            except (RedisError, OSError, TimeoutError, ValueError):
                # Fall back to initial delivery count when Redis retry counter fails.
                return 1

    local_counts: dict[str, int] | None = getattr(queue, "_delivery_attempts", None)
    if local_counts is None:
        local_counts = {}
        try:
            queue._delivery_attempts = local_counts
        except AttributeError:
            # Slotted/frozen queue doubles cannot attach _delivery_attempts; treat as first attempt.
            return 1
    current = local_counts.get(message_id, 0) + 1
    local_counts[message_id] = current
    return current


async def clear_delivery_counter(queue: Any, *, message_id: str, job_id: str) -> None:
    redis_client = getattr(queue, "_redis", None)
    delete_fn = getattr(redis_client, "delete", None) if redis_client is not None else None
    if callable(delete_fn):
        try:
            await await_redis(delete_fn(f"ai:ingest:attempts:{job_id}"))
        except (RedisError, OSError, TimeoutError):
            # Best-effort cleanup; key already carries a bounded TTL.
            pass
    local_counts: dict[str, int] | None = getattr(queue, "_delivery_attempts", None)
    if isinstance(local_counts, dict):
        local_counts.pop(message_id, None)


async def write_dead_letter(
    queue: Any,
    *,
    message_id: str,
    payload: QueuedIngestionPayload,
    error: str,
    delivery_count: int,
) -> bool:
    """Write a terminal failure to DLQ when the queue adapter supports it."""
    dead_letter = getattr(queue, "dead_letter", None)
    if not callable(dead_letter):
        return True
    dead_letter_fn = cast(Callable[..., Awaitable[Any]], dead_letter)
    try:
        await dead_letter_fn(
            message_id=message_id,
            payload=payload,
            error=error,
            delivery_count=delivery_count,
        )
        return True
    except (RedisError, OSError, TimeoutError, RuntimeError, ValueError, TypeError) as exc:
        logger.error(
            "Failed writing ingestion job %s to dead-letter stream: %s", payload.job_id, exc
        )
        return False


async def heartbeat_message(
    queue: Any,
    *,
    consumer_name: str,
    message_id: str,
    stop_event: asyncio.Event,
) -> None:
    """Refresh Redis ownership while a document is being processed."""
    heartbeat = getattr(queue, "heartbeat", None)
    if not callable(heartbeat):
        await stop_event.wait()
        return
    heartbeat_fn = cast(Callable[..., Awaitable[Any]], heartbeat)
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=HEARTBEAT_INTERVAL_SECONDS)
        except TimeoutError:
            try:
                await heartbeat_fn(consumer_name=consumer_name, message_id=message_id)
            except (RedisError, OSError, TimeoutError, RuntimeError, ValueError, TypeError) as exc:
                logger.warning("Ingestion heartbeat failed for %s: %s", message_id, exc)
        except asyncio.CancelledError:
            raise


async def process_queued_message(
    *,
    message_id: str,
    payload: QueuedIngestionPayload,
    pipeline: IngestionPipeline,
    store: RedisIngestionJobStore,
    queue: RedisIngestionQueue,
    semaphore: asyncio.Semaphore,
    consumer_name: str = "worker",
    max_deliveries: int = MAX_DELIVERY_ATTEMPTS,
) -> None:
    async with semaphore:
        delivery_count = await resolve_delivery_attempts(
            queue,
            message_id=message_id,
            job_id=payload.job_id,
        )
        now = _utc_now_iso()
        existing = await store.get(payload.job_id)
        active = (
            existing.model_copy(
                update={
                    "status": "running",
                    "stage": "processing",
                    "progress_percent": 10,
                    "attempts": delivery_count,
                    "updated_at": now,
                }
            )
            if existing is not None
            else IngestionJobRecord(
                job_id=payload.job_id,
                status="running",
                space_id=payload.space_id,
                source_type=payload.source_type,
                source_id=payload.source_id,
                title=payload.title,
                stage="processing",
                progress_percent=10,
                attempts=delivery_count,
                created_at=now,
                updated_at=now,
            )
        )
        await store.save(active)

        should_ack = False
        heartbeat_stop = asyncio.Event()
        heartbeat_task = asyncio.create_task(
            heartbeat_message(
                queue,
                consumer_name=consumer_name,
                message_id=message_id,
                stop_event=heartbeat_stop,
            )
        )
        try:
            raw_bytes: bytes | None = None
            if payload.spool_path:
                raw_bytes = await asyncio.to_thread(read_spool_bytes, payload.spool_path)
            request = IngestDocumentRequest(
                space_id=payload.space_id,
                source_type=payload.source_type,
                source_id=payload.source_id,
                title=payload.title,
                filename=payload.filename,
                mime_type=payload.mime_type,
                raw_bytes=raw_bytes,
                content=payload.content,
                url=payload.url,
                metadata=dict(payload.metadata),
            )
            result = await pipeline.ingest(request)
            await store.save(
                active.model_copy(
                    update={
                        "status": "completed",
                        "stage": "completed",
                        "progress_percent": 100,
                        "title": result.title,
                        "pages_parsed": result.pages_parsed,
                        "chunks_indexed": result.chunks_indexed,
                        "error": "",
                        "updated_at": _utc_now_iso(),
                    }
                )
            )
            should_ack = True
        except asyncio.CancelledError:
            raise
        except (ValueError, LookupError, FileNotFoundError) as exc:
            # Permanent input/parse error: mark failed, ACK, and clean up spool file.
            logger.warning("Worker ingestion job %s failed permanently (%s)", payload.job_id, exc)
            dead_lettered = await write_dead_letter(
                queue,
                message_id=message_id,
                payload=payload,
                error=str(exc),
                delivery_count=delivery_count,
            )
            await store.save(
                active.model_copy(
                    update={
                        "status": "failed",
                        "stage": "failed",
                        "dead_lettered": dead_lettered,
                        "error": str(exc),
                        "updated_at": _utc_now_iso(),
                    }
                )
            )
            should_ack = dead_lettered
        except (httpx.HTTPError, RedisError, RuntimeError, OSError, TimeoutError) as exc:
            if delivery_count >= max_deliveries:
                logger.error(
                    "Worker ingestion job %s exhausted %d deliveries; dead-lettering (%s)",
                    payload.job_id,
                    delivery_count,
                    exc,
                )
                dead_lettered = await write_dead_letter(
                    queue,
                    message_id=message_id,
                    payload=payload,
                    error=f"Exceeded {max_deliveries} delivery attempts: {exc}",
                    delivery_count=delivery_count,
                )
                await store.save(
                    active.model_copy(
                        update={
                            "status": "failed",
                            "stage": "failed",
                            "dead_lettered": dead_lettered,
                            "error": f"Exceeded {max_deliveries} delivery attempts: {exc}",
                            "updated_at": _utc_now_iso(),
                        }
                    )
                )
                should_ack = dead_lettered
            else:
                # Transient infra error: leave un-ACKed and preserve spool so PEL reclaim retries.
                logger.warning(
                    "Worker ingestion job %s hit transient error on attempt %d/%d (%s); leaving pending",
                    payload.job_id,
                    delivery_count,
                    max_deliveries,
                    exc,
                )
                should_ack = False
        except Exception as exc:
            logger.exception("Worker ingestion job %s crashed unexpectedly", payload.job_id)
            dead_lettered = await write_dead_letter(
                queue,
                message_id=message_id,
                payload=payload,
                error=f"{type(exc).__name__}: {exc}",
                delivery_count=delivery_count,
            )
            await store.save(
                active.model_copy(
                    update={
                        "status": "failed",
                        "stage": "failed",
                        "dead_lettered": dead_lettered,
                        "error": f"{type(exc).__name__}: {exc}",
                        "updated_at": _utc_now_iso(),
                    }
                )
            )
            should_ack = dead_lettered
        finally:
            heartbeat_stop.set()
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
            if should_ack:
                await queue.ack(message_id)
                await asyncio.to_thread(cleanup_spool_file, payload.spool_path)
                await clear_delivery_counter(queue, message_id=message_id, job_id=payload.job_id)


async def read_ingestion_batch(
    queue: RedisIngestionQueue,
    *,
    consumer_name: str,
    count: int,
    block_ms: int = 1000,
) -> list[tuple[str, QueuedIngestionPayload]]:
    """Keep transient Redis poll timeouts from terminating the worker process."""
    try:
        return await queue.read_batch(
            consumer_name=consumer_name,
            count=count,
            block_ms=block_ms,
        )
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Ingestion queue poll failed; retrying without stopping worker: %s", exc)
        await asyncio.sleep(0)
        return []


async def publish_worker_heartbeat(queue: RedisIngestionQueue, worker_id: str) -> None:
    """Publish best-effort queue liveness without turning telemetry into a crash source."""
    heartbeat_raw = getattr(queue, "heartbeat_worker", None)
    if not callable(heartbeat_raw):
        return
    heartbeat_fn = cast(Callable[..., Awaitable[Any]], heartbeat_raw)
    try:
        await heartbeat_fn(worker_id=worker_id)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Ingestion worker heartbeat failed: %s", exc)
