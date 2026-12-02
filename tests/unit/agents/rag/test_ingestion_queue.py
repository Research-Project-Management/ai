"""Unit tests for Phase 2 decoupled ingestion queue, spooling, and 1-RTT Lua stream publish."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from ai.agents.rag.ingestion.contracts import IngestDocumentRequest
from ai.agents.rag.ingestion.jobs import IngestionJobRunner, InMemoryIngestionJobStore
from ai.agents.rag.ingestion.queue import (
    QueuedIngestionPayload,
    RedisIngestionQueue,
    cleanup_spool_file,
    read_spool_bytes,
    write_spool_bytes,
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
