"""Unit tests for decoupled ingestion queue, payload spooling, and atomic stream publishing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from ai.agents.rag.capabilities.ingestion.job_runner import IngestionJobRunner
from ai.agents.rag.capabilities.ingestion.job_store import InMemoryIngestionJobStore
from ai.agents.rag.capabilities.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
    cleanup_spool_file,
    read_spool_bytes,
    write_spool_bytes,
)
from ai.shared.contracts.knowledge_ports import (
    IngestDocumentRequest,
    IngestionJobRecord,
)
from ai.shared.persistence.stream import RedisStreamHub


class _FakePipeline:
    max_file_bytes = 20 * 1024 * 1024

    async def ingest(self, request: IngestDocumentRequest) -> Any:
        raise AssertionError(f"Inline ingest should not run in worker mode: {request.source_id}")


class _FakeExternalQueue:
    def __init__(self) -> None:
        self.enqueued: list[QueuedIngestionPayload] = []

    async def enqueue(self, payload: QueuedIngestionPayload) -> str:
        self.enqueued.append(payload)
        return f"1-{len(self.enqueued)}"


class _FakeRedisStream:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def xclaim(self, **kwargs: Any) -> list[Any]:
        self.calls.append(("xclaim", kwargs))
        return []

    async def xadd(self, key: str, fields: dict[str, Any]) -> str:
        self.calls.append((key, fields))
        return "9-0"


async def test_ingestion_runner_spools_bytes_and_enqueues_to_external_queue(
    tmp_path: Path,
) -> None:
    store = InMemoryIngestionJobStore()
    fake_queue = _FakeExternalQueue()
    runner = IngestionJobRunner(
        cast(Any, _FakePipeline()),
        store,
        external_queue=cast(RedisIngestionQueue, fake_queue),
        spool_dir=str(tmp_path),
    )

    record = await runner.enqueue(
        IngestDocumentRequest(
            space_id="sp-1",
            source_type="file",
            source_id="doc-9",
            title="Paper",
            filename="paper.pdf",
            mime_type="application/pdf",
            raw_bytes=b"%PDF-1.7 sample",
        )
    )
    assert record.status == "queued"
    assert len(fake_queue.enqueued) == 1
    payload = fake_queue.enqueued[0]
    assert payload.job_id == record.job_id
    assert payload.spool_path is not None
    assert read_spool_bytes(payload.spool_path) == b"%PDF-1.7 sample"

    cleanup_spool_file(payload.spool_path)
    assert not Path(payload.spool_path).exists()


async def test_redis_ingestion_queue_refreshes_ownership_and_writes_dlq() -> None:
    redis = _FakeRedisStream()
    queue = RedisIngestionQueue(
        redis,
        stream_key="ai:ingest:queue",
        group_name="workers",
        dead_letter_stream_key="ai:ingest:dlq",
    )
    payload = QueuedIngestionPayload(
        job_id="job-1",
        space_id="sp-1",
        source_type="file",
        source_id="paper-1",
    )

    await queue.heartbeat(consumer_name="worker-1", message_id="1-0")
    dlq_id = await queue.dead_letter(
        message_id="1-0",
        payload=payload,
        error="embedding provider unavailable",
        delivery_count=5,
    )

    assert dlq_id == "9-0"
    assert redis.calls[0] == (
        "xclaim",
        {
            "name": "ai:ingest:queue",
            "groupname": "workers",
            "consumername": "worker-1",
            "min_idle_time": 0,
            "message_ids": ["1-0"],
        },
    )
    assert redis.calls[1][0] == "ai:ingest:dlq"
    assert redis.calls[1][1]["job_id"] == "job-1"
    assert redis.calls[1][1]["delivery_count"] == "5"


async def test_redis_ingestion_queue_normalizes_binary_stream_ids() -> None:
    class _BinaryRedis:
        async def xadd(self, _key: str, _fields: dict[str, Any], **_kwargs: Any) -> bytes:
            return b"12-0"

    queue = RedisIngestionQueue(cast(Any, _BinaryRedis()))
    payload = QueuedIngestionPayload(
        job_id="job-binary-id",
        space_id="sp-1",
        source_type="text",
        source_id="paper-binary-id",
    )

    assert await queue.enqueue(payload) == "12-0"
    decoded = queue._decode_message_list(
        [
            [
                b"12-0",
                {b"payload": payload.model_dump_json().encode("utf-8")},
            ]
        ]
    )
    assert decoded == [("12-0", payload)]


async def test_redis_ingestion_queue_publishes_worker_heartbeat() -> None:
    class _HeartbeatRedis:
        def __init__(self) -> None:
            self.call: tuple[str, str, int] | None = None

        async def set(self, key: str, value: str, *, ex: int) -> bool:
            self.call = (key, value, ex)
            return True

    redis = _HeartbeatRedis()
    queue = RedisIngestionQueue(cast(Any, redis), stream_key="stream")
    await queue.heartbeat_worker(worker_id="worker-a", ttl_seconds=20)
    assert redis.call == ("stream:worker:worker-a", "1", 20)


def test_ingestion_job_record_exposes_progress_and_delivery_metadata() -> None:
    record = IngestionJobRecord(
        job_id="job-1",
        status="running",
        stage="processing",
        progress_percent=10,
        attempts=2,
        space_id="sp-1",
        source_type="file",
        source_id="paper-1",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:01:00+00:00",
    )

    assert record.progress_percent == 10
    assert record.attempts == 2
    assert record.dead_lettered is False


def test_spool_write_read_cleanup_roundtrip(tmp_path: Path) -> None:
    path = write_spool_bytes(str(tmp_path), "job-abc", b"hello-bytes")
    assert read_spool_bytes(path) == b"hello-bytes"
    cleanup_spool_file(path)
    assert not Path(path).exists()


async def test_redis_stream_hub_publish_uses_single_rtt_lua() -> None:
    calls: list[tuple[Any, ...]] = []

    class _FakeLuaRedis:
        async def eval(self, script: str, numkeys: int, *args: Any) -> int:
            calls.append((script, numkeys, args))
            return 7

    hub = RedisStreamHub(_FakeLuaRedis(), ttl_seconds=120, max_events_per_run=500)
    env = await hub.publish("sp-1", "chat-1", "run-1", "token", {"text": "hi"})
    assert env.seq == 7
    assert env.type == "token"
    assert env.data == {"text": "hi"}
    assert len(calls) == 1
    assert calls[0][1] == 3
    assert "XADD" in calls[0][0]
