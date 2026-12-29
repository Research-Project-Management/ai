"""Dedicated headless background worker consuming Redis Streams ingestion jobs."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import time
from contextlib import AsyncExitStack
from typing import Any

import psycopg
from redis.exceptions import RedisError

from ai.agents.rag.capabilities.ingestion.job_store import RedisIngestionJobStore
from ai.agents.rag.capabilities.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
)
from ai.agents.rag.module import build_rag_module
from ai.composition.builder import build_models, enter_infra
from ai.shared.config.server import AppEnvironment
from ai.shared.config.settings import Settings
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.persistence.retention import prune_expired_checkpoints
from ai.shared.resilience.logging import configure_logging
from ai.workers.ingestion_processor import (
    process_queued_message as _process_queued_message,
)
from ai.workers.ingestion_processor import (
    publish_worker_heartbeat as _publish_worker_heartbeat,
)
from ai.workers.ingestion_processor import (
    read_ingestion_batch as _read_ingestion_batch,
)

logger = logging.getLogger(__name__)

_RECLAIM_INTERVAL_SECONDS = 60.0
_RECLAIM_MIN_IDLE_MS = 120_000
_RETENTION_INTERVAL_SECONDS = 6 * 3600.0


async def run_worker(settings: Settings | None = None) -> None:
    """Run the Redis Streams ingestion worker with graceful SIGTERM draining."""
    cfg = settings or Settings()
    worker_id = socket.gethostname()
    consumer_name = f"worker-{worker_id}-{os.getpid()}"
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
        for m in (models.default, models.orchestrator, models.execution):
            if isinstance(m, ContextAwareChatRunnable) and id(m) not in seen_models:
                seen_models.add(id(m))
                stack.push_async_callback(m.aclose)
        allow_remote = cfg.server.app_env != AppEnvironment.TEST
        rag = build_rag_module(
            llm=models.execution,
            knowledge_store=infra.knowledge_store,
            ingestion_config=cfg.ingestion,
            rerank_config=cfg.rerank,
            rag_config=cfg.rag,
            allow_remote_rerank=allow_remote,
            backend_url=cfg.server.backend_url,
            internal_api_key=cfg.server.internal_api_key.get_secret_value().strip(),
            http_client=infra.http,
            redis_client=infra.redis_cache or infra.redis,
            lock_redis_client=infra.redis,
        )
        stack.push_async_callback(rag.aclose)
        store = RedisIngestionJobStore(infra.redis, ttl_seconds=cfg.ingestion.job_ttl_seconds)
        queue = RedisIngestionQueue(
            infra.redis,
            stream_key=cfg.ingestion.queue_stream_key,
            group_name=cfg.ingestion.queue_group_name,
            max_queue_size=cfg.ingestion.max_queue_size,
            dead_letter_stream_key=cfg.ingestion.queue_dead_letter_stream_key,
        )
        await queue.ensure_group()
        await _publish_worker_heartbeat(queue, worker_id)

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
                    consumer_name=consumer_name,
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
                except (psycopg.Error, OSError, RuntimeError, TimeoutError) as exc:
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
                try:
                    reclaimed = await queue.reclaim_stale(
                        consumer_name=consumer_name,
                        min_idle_ms=_RECLAIM_MIN_IDLE_MS,
                        count=available,
                    )
                except (RedisError, OSError, TimeoutError) as exc:
                    logger.warning("Ingestion reclaim failed; continuing worker loop: %s", exc)
                    reclaimed = []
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

            entries = await _read_ingestion_batch(
                queue,
                consumer_name=consumer_name,
                count=available,
                block_ms=1000,
            )
            await _publish_worker_heartbeat(queue, worker_id)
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
