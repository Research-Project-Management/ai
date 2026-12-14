"""Durable Redis Streams queue and spool helpers for decoupled `ai-worker` ingestion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from ai.shared.resilience.contracts import await_redis

logger = logging.getLogger(__name__)


class QueuedIngestionPayload(BaseModel):
    """Lightweight Redis Stream envelope referencing spooled bytes or inline text."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    space_id: str
    source_type: str
    source_id: str
    title: str = ""
    filename: str = ""
    mime_type: str = ""
    content: str = ""
    url: str | None = None
    spool_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def write_spool_bytes(spool_dir: str, job_id: str, data: bytes) -> str:
    """Persist uploaded binary bytes to the shared spool directory off the API heap."""
    root = Path(spool_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{job_id}.bin"
    target.write_bytes(data)
    return str(target)


def read_spool_bytes(spool_path: str) -> bytes:
    """Read spooled binary bytes from the shared spool directory."""
    return Path(spool_path).read_bytes()


def cleanup_spool_file(spool_path: str | None) -> None:
    """Best-effort removal of a processed spool file."""
    if not spool_path:
        return
    try:
        Path(spool_path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed removing spool file %s (%s)", spool_path, exc)


class RedisIngestionQueue:
    """Redis Streams consumer-group queue for decoupled document ingestion workers."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        stream_key: str = "ai:ingest:queue",
        group_name: str = "ai-ingest-workers",
        max_queue_size: int = 50,
        dead_letter_stream_key: str | None = None,
    ) -> None:
        self._redis = redis_client
        self._stream_key = stream_key
        self._group_name = group_name
        self._max_queue_size = max(1, max_queue_size)
        self._dead_letter_stream_key = dead_letter_stream_key or f"{stream_key}:dlq"

    @property
    def stream_key(self) -> str:
        return self._stream_key

    @property
    def group_name(self) -> str:
        return self._group_name

    @property
    def dead_letter_stream_key(self) -> str:
        return self._dead_letter_stream_key

    async def ensure_group(self) -> None:
        """Idempotently create the Redis Streams consumer group."""
        try:
            await await_redis(
                self._redis.xgroup_create(
                    name=self._stream_key,
                    groupname=self._group_name,
                    id="0",
                    mkstream=True,
                )
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def enqueue(self, payload: QueuedIngestionPayload) -> str:
        """Push a serialized ingestion envelope onto the stream."""
        raw_msg_id = await await_redis(
            self._redis.xadd(
                self._stream_key,
                {"payload": payload.model_dump_json()},
                maxlen=max(self._max_queue_size * 4, 200),
                approximate=True,
            )
        )
        if isinstance(raw_msg_id, bytes):
            return raw_msg_id.decode("utf-8", errors="ignore")
        return str(raw_msg_id)

    async def read_batch(
        self,
        *,
        consumer_name: str,
        count: int = 1,
        # Keep the blocking interval below the default Redis socket timeout
        # so an idle queue does not turn a normal poll into a worker crash.
        block_ms: int = 1000,
    ) -> list[tuple[str, QueuedIngestionPayload]]:
        """Read up to `count` undelivered messages for `consumer_name`."""
        raw: Any = await await_redis(
            self._redis.xreadgroup(
                groupname=self._group_name,
                consumername=consumer_name,
                streams={self._stream_key: ">"},
                count=count,
                block=block_ms,
            )
        )
        return self._decode_entries(raw)

    async def reclaim_stale(
        self,
        *,
        consumer_name: str,
        min_idle_ms: int = 120_000,
        count: int = 4,
    ) -> list[tuple[str, QueuedIngestionPayload]]:
        """Claim pending messages stranded by crashed workers via `XAUTOCLAIM`."""
        raw: Any = await await_redis(
            self._redis.xautoclaim(
                name=self._stream_key,
                groupname=self._group_name,
                consumername=consumer_name,
                min_idle_time=min_idle_ms,
                start_id="0-0",
                count=count,
            )
        )
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            return []
        entries = raw[1]
        if not isinstance(entries, list):
            return []
        return self._decode_message_list(entries)

    async def ack(self, message_id: str) -> None:
        """Acknowledge a processed stream message."""
        await await_redis(self._redis.xack(self._stream_key, self._group_name, message_id))

    async def heartbeat(self, *, consumer_name: str, message_id: str) -> None:
        """Refresh ownership of a long-running pending message for the same consumer."""
        await await_redis(
            self._redis.xclaim(
                name=self._stream_key,
                groupname=self._group_name,
                consumername=consumer_name,
                min_idle_time=0,
                message_ids=[message_id],
            )
        )

    async def heartbeat_worker(self, *, worker_id: str, ttl_seconds: int = 15) -> None:
        """Publish a short-lived worker liveness marker for container healthchecks."""
        key = f"{self._stream_key}:worker:{worker_id}"
        await await_redis(self._redis.set(key, "1", ex=max(5, ttl_seconds)))

    async def dead_letter(
        self,
        *,
        message_id: str,
        payload: QueuedIngestionPayload,
        error: str,
        delivery_count: int,
    ) -> str:
        """Persist a terminally failed message for inspection and replay."""
        return str(
            await await_redis(
                self._redis.xadd(
                    self._dead_letter_stream_key,
                    {
                        "message_id": message_id,
                        "job_id": payload.job_id,
                        "delivery_count": str(delivery_count),
                        "error": error[:2_000],
                        "payload": payload.model_dump_json(),
                    },
                )
            )
        )

    def _decode_entries(self, raw: Any) -> list[tuple[str, QueuedIngestionPayload]]:
        if not isinstance(raw, list):
            return []
        decoded: list[tuple[str, QueuedIngestionPayload]] = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], list):
                decoded.extend(self._decode_message_list(item[1]))
        return decoded

    def _decode_message_list(self, messages: list[Any]) -> list[tuple[str, QueuedIngestionPayload]]:
        results: list[tuple[str, QueuedIngestionPayload]] = []
        for entry in messages:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            msg_id, fields = entry
            if isinstance(msg_id, bytes):
                msg_id = msg_id.decode("utf-8", errors="ignore")
            if not isinstance(fields, dict):
                continue
            raw_payload = fields.get("payload") or fields.get(b"payload")
            if isinstance(raw_payload, bytes):
                raw_payload = raw_payload.decode("utf-8", errors="ignore")
            if not isinstance(raw_payload, str) or not raw_payload.strip():
                continue
            try:
                parsed = QueuedIngestionPayload.model_validate_json(raw_payload)
            except ValueError as exc:
                logger.warning("Skipping corrupt ingestion queue message %s (%s)", msg_id, exc)
                continue
            if not isinstance(msg_id, str) or not msg_id.strip():
                continue
            results.append((msg_id, parsed))
        return results
