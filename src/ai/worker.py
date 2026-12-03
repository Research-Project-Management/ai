"""Dedicated headless background worker consuming Redis Streams ingestion jobs."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from typing import Any

import httpx
from redis.exceptions import RedisError

from ai.agents.rag.ingestion.contracts import IngestDocumentRequest
from ai.agents.rag.ingestion.jobs import IngestionJobRecord, RedisIngestionJobStore
from ai.agents.rag.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
    cleanup_spool_file,
    read_spool_bytes,
)
from ai.agents.rag.module import build_rag_module
from ai.runtime_builder import build_models, enter_infra
from ai.shared.config.server import AppEnvironment
from ai.shared.config.settings import Settings
from ai.shared.llm.factory import ContextAwareChatRunnable
from ai.shared.persistence.retention import prune_expired_checkpoints
from ai.shared.resilience.logging import configure_logging

logger = logging.getLogger(__name__)

_RECLAIM_INTERVAL_SECONDS = 60.0
_RECLAIM_MIN_IDLE_MS = 120_000
_RETENTION_INTERVAL_SECONDS = 6 * 3600.0


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


async def _process_queued_message(
    *,
    message_id: str,
    payload: QueuedIngestionPayload,
    pipeline: IngestionPipeline,
    store: RedisIngestionJobStore,
    queue: RedisIngestionQueue,
    semaphore: asyncio.Semaphore,
) -> None:
    async with semaphore:
        now = _utc_now_iso()
        existing = await store.get(payload.job_id)
        active = (
            existing.model_copy(update={"status": "running", "updated_at": now})
            if existing is not None
            else IngestionJobRecord(
                job_id=payload.job_id,
                status="running",
                space_id=payload.space_id,
                source_type=payload.source_type,
                source_id=payload.source_id,
                title=payload.title,
                created_at=now,
                updated_at=now,
            )
        )
        await store.save(active)

        should_ack = False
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
            await store.save(
                active.model_copy(
                    update={
                        "status": "failed",
                        "error": str(exc),
                        "updated_at": _utc_now_iso(),
                    }
                )
            )
            should_ack = True
        except (httpx.HTTPError, RedisError, RuntimeError, OSError, TimeoutError) as exc:
            # Transient infra error: leave un-ACKed and preserve spool so PEL reclaim retries.
            logger.warning(
                "Worker ingestion job %s hit transient error (%s); leaving pending for retry",
                payload.job_id,
                exc,
            )
            should_ack = False
        finally:
            if should_ack:
                await queue.ack(message_id)
                await asyncio.to_thread(cleanup_spool_file, payload.spool_path)


async def run_worker(settings: Settings | None = None) -> None:
    """Run the Redis Streams ingestion worker with graceful SIGTERM draining."""
    cfg = settings or Settings()
    consumer_name = f"worker-{socket.gethostname()}-{os.getpid()}"
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows event loops do not support add_signal_handler; KeyboardInterrupt stops loop.
            pass

    async with AsyncExitStack() as stack:
        infra = await enter_infra(stack, cfg)
        if infra.redis is None:
            raise RuntimeError("ai-worker requires REDIS_URL to consume ingestion jobs.")

        models = build_models(cfg)
        seen_models: set[int] = set()
        for m in (models.default, models.fast, models.router, models.agent):
            if isinstance(m, ContextAwareChatRunnable) and id(m) not in seen_models:
                seen_models.add(id(m))
                stack.push_async_callback(m.aclose)
        allow_remote = cfg.server.app_env != AppEnvironment.TEST
        rag = build_rag_module(
            llm=models.agent,
            knowledge_store=infra.knowledge_store,
            ingestion_config=cfg.ingestion,
            rerank_config=cfg.rerank,
            workflow_config=cfg.rag,
            allow_remote_rerank=allow_remote,
            backend_url=cfg.library.backend_url,
            internal_api_key=cfg.server.internal_api_key.get_secret_value().strip(),
            http_client=infra.http,
            redis_client=infra.redis_cache or infra.redis,
            lock_redis_client=infra.redis,
        )
        store = RedisIngestionJobStore(infra.redis, ttl_seconds=cfg.ingestion.job_ttl_seconds)
        queue = RedisIngestionQueue(
            infra.redis,
            stream_key=cfg.ingestion.queue_stream_key,
            group_name=cfg.ingestion.queue_group_name,
            max_queue_size=cfg.ingestion.max_queue_size,
        )
        await queue.ensure_group()

        max_concurrency = max(1, cfg.ingestion.max_concurrency)
        semaphore = asyncio.Semaphore(max_concurrency)
        in_flight: set[asyncio.Task[Any]] = set()
        last_reclaim = 0.0
        last_retention = 0.0

        logger.info(
            "Flux AI worker started (consumer=%s, stream=%s, group=%s, concurrency=%d)",
            consumer_name,
            queue.stream_key,
            queue.group_name,
            max_concurrency,
        )

        def _on_task_done(done_task: asyncio.Task[Any]) -> None:
            in_flight.discard(done_task)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.error("Unhandled worker ingestion task crash: %s", exc, exc_info=exc)

        def _spawn(msg_id: str, payload: QueuedIngestionPayload) -> None:
            task = asyncio.create_task(
                _process_queued_message(
                    message_id=msg_id,
                    payload=payload,
                    pipeline=rag.ingestion_pipeline,
                    store=store,
                    queue=queue,
                    semaphore=semaphore,
                )
            )
            in_flight.add(task)
            task.add_done_callback(_on_task_done)

        while not stop_event.is_set():
            now_mono = time.monotonic()
            if (
                cfg.database.postgres.is_configured
                and now_mono - last_retention >= _RETENTION_INTERVAL_SECONDS
            ):
                last_retention = now_mono
                try:
                    await prune_expired_checkpoints(
                        cfg.database.postgres.database_url.get_secret_value(),
                        retention_days=cfg.database.postgres.pg_checkpoint_retention_days,
                    )
                except (OSError, RuntimeError, TimeoutError) as exc:
                    logger.warning("Checkpoint retention prune skipped (%s)", exc)

            available = max_concurrency - len(in_flight)
            if available <= 0:
                await asyncio.wait(
                    in_flight,
                    timeout=1.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                continue

            if now_mono - last_reclaim >= _RECLAIM_INTERVAL_SECONDS:
                last_reclaim = now_mono
                reclaimed = await queue.reclaim_stale(
                    consumer_name=consumer_name,
                    min_idle_ms=_RECLAIM_MIN_IDLE_MS,
                    count=available,
                )
                for msg_id, payload in reclaimed:
                    logger.info("Reclaimed stale ingestion job %s (%s)", payload.job_id, msg_id)
                    _spawn(msg_id, payload)

            available = max_concurrency - len(in_flight)
            if available <= 0:
                await asyncio.wait(
                    in_flight,
                    timeout=1.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                continue

            entries = await queue.read_batch(
                consumer_name=consumer_name,
                count=available,
                block_ms=2000,
            )
            for msg_id, payload in entries:
                _spawn(msg_id, payload)

        if in_flight:
            logger.info("Draining %d in-flight ingestion job(s) before exit...", len(in_flight))
            await asyncio.gather(*in_flight, return_exceptions=True)


def main() -> None:
    """CLI entrypoint for `python -m ai.worker`."""
    cfg = Settings()
    configure_logging(app_env=cfg.server.app_env.value)
    try:
        asyncio.run(run_worker(cfg))
    except KeyboardInterrupt:
        logger.info("Flux AI worker stopped by interrupt.")


if __name__ == "__main__":
    main()
