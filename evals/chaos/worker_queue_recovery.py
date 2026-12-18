"""Verify Redis Streams worker crash recovery and redelivery end to end.

The first consumer receives a job and fails with a transient infrastructure
error, leaving the entry pending. A second consumer then claims the stale
entry, processes it successfully, and acknowledges it. This exercises the
actual Redis consumer-group protocol used by ``ai.worker`` without requiring
an embedding provider or a running worker container.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, cast

from redis.asyncio import Redis

from ai.agents.rag.capabilities.ingestion.job_store import RedisIngestionJobStore
from ai.agents.rag.capabilities.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
)
from ai.shared.contracts.knowledge_ports import IngestResult
from ai.worker import _process_queued_message


class _FailOncePipeline:
    """Simulate a transient provider failure followed by a successful retry."""

    def __init__(self) -> None:
        self.calls = 0

    async def ingest(self, _request: object) -> IngestResult:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("synthetic provider interruption")
        return IngestResult(
            space_id="space-recovery",
            source_type="text",
            source_id="paper-recovery",
            title="Recovery paper",
            pages_parsed=1,
            chunks_indexed=3,
        )


async def _run(redis_url: str) -> dict[str, object]:
    suffix = uuid.uuid4().hex
    stream = f"ai:eval:worker-recovery:{suffix}"
    group = f"group-{suffix}"
    dlq = f"{stream}:dlq"
    job_id = f"job-{suffix}"
    redis = Redis.from_url(redis_url, decode_responses=False)
    queue = RedisIngestionQueue(
        redis,
        stream_key=stream,
        group_name=group,
        dead_letter_stream_key=dlq,
    )
    store = RedisIngestionJobStore(redis, ttl_seconds=300)
    pipeline = _FailOncePipeline()
    payload = QueuedIngestionPayload(
        job_id=job_id,
        space_id="space-recovery",
        source_type="text",
        source_id="paper-recovery",
        title="Recovery paper",
        content="A small deterministic recovery document.",
    )
    try:
        await queue.ensure_group()
        message_id = await queue.enqueue(payload)
        first = await queue.read_batch(consumer_name="worker-a", count=1, block_ms=100)
        if len(first) != 1 or first[0][0] != message_id:
            raise RuntimeError("worker-a did not receive the queued message")

        semaphore = asyncio.Semaphore(1)
        await _process_queued_message(
            message_id=message_id,
            payload=first[0][1],
            pipeline=cast(Any, pipeline),
            store=store,
            queue=queue,
            semaphore=semaphore,
            consumer_name="worker-a",
            max_deliveries=5,
        )
        pending_before = await redis.xpending(stream, group)
        if not isinstance(pending_before, dict) or int(pending_before.get("pending", 0)) != 1:
            raise RuntimeError(f"transient failure was not left pending: {pending_before!r}")

        # Keep the wait short while still crossing Redis's idle-time threshold.
        await asyncio.sleep(0.05)
        reclaimed = await queue.reclaim_stale(
            consumer_name="worker-b",
            min_idle_ms=1,
            count=1,
        )
        if len(reclaimed) != 1 or reclaimed[0][0] != message_id:
            raise RuntimeError(f"worker-b did not reclaim the pending message: {reclaimed!r}")

        await _process_queued_message(
            message_id=message_id,
            payload=reclaimed[0][1],
            pipeline=cast(Any, pipeline),
            store=store,
            queue=queue,
            semaphore=semaphore,
            consumer_name="worker-b",
            max_deliveries=5,
        )
        record = await store.get(job_id)
        pending_after = await redis.xpending(stream, group)
        if record is None or record.status != "completed":
            raise RuntimeError(f"recovered job did not complete: {record!r}")
        if not isinstance(pending_after, dict) or int(pending_after.get("pending", 0)) != 0:
            raise RuntimeError(f"recovered message was not acknowledged: {pending_after!r}")

        return {
            "evaluation_id": f"worker_queue_recovery_{time.strftime('%Y-%m-%d')}",
            "status": "PASS",
            "stream": stream,
            "group": group,
            "message_id": message_id,
            "worker_a": "transient failure left message pending",
            "worker_b": "stale message reclaimed and completed",
            "pipeline_calls": pipeline.calls,
            "attempts": record.attempts,
            "pending_before_reclaim": int(pending_before["pending"]),
            "pending_after_ack": int(pending_after["pending"]),
        }
    finally:
        await redis.delete(stream, dlq, f"ai:ingest:job:{job_id}", f"ai:ingest:attempts:{job_id}")
        await redis.aclose()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--redis-url", default="redis://127.0.0.1:18679/0")
    parser.add_argument(
        "--output",
        default="evals/research/orchestrator_worker_queue_recovery_2026-12-14.json",
    )
    args = parser.parse_args()
    result = asyncio.run(_run(args.redis_url))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
