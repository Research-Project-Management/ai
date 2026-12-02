"""In-memory and Redis Streams (`XADD`/`XRANGE`/`XREAD BLOCK`) adapters for `RunStreamHub`."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

from redis.exceptions import RedisError

from ai.shared.contracts.stream import (
    RunLifecycleStatus,
    RunStreamHub,
    RunStreamState,
    StreamEnvelope,
)
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)

_PUBLISH_LUA = """
local seq_key = KEYS[1]
local stream_key = KEYS[2]
local meta_key = KEYS[3]
local ttl = tonumber(ARGV[1])
local max_events = tonumber(ARGV[2])
local run_id_json = ARGV[3]
local event_type_json = ARGV[4]
local data_json = ARGV[5]

local seq = redis.call('INCR', seq_key)
redis.call('EXPIRE', seq_key, ttl)
local env_json = '{"seq":' .. seq .. ',"run_id":' .. run_id_json .. ',"type":' .. event_type_json .. ',"data":' .. data_json .. '}'
local meta_json = '{"run_id":' .. run_id_json .. ',"status":"running","last_seq":' .. seq .. '}'
redis.call('XADD', stream_key, 'MAXLEN', '~', max_events, '*', 'seq', tostring(seq), 'payload', env_json)
redis.call('EXPIRE', stream_key, ttl)
redis.call('SET', meta_key, meta_json, 'EX', ttl)
return seq
"""

_CLOSE_LUA = """
local meta_key = KEYS[1]
local stream_key = KEYS[2]
local seq_key = KEYS[3]
local ttl = tonumber(ARGV[1])
local run_id = ARGV[2]
local run_id_json = ARGV[3]
local status_json = ARGV[4]

local raw_meta = redis.call('GET', meta_key)
if not raw_meta then
  return 0
end
local ok, parsed = pcall(cjson.decode, raw_meta)
if not ok or type(parsed) ~= 'table' or parsed['run_id'] ~= run_id then
  return 0
end
local raw_seq = redis.call('GET', seq_key)
local last_seq = tonumber(raw_seq) or 0
local meta_json = '{"run_id":' .. run_id_json .. ',"status":' .. status_json .. ',"last_seq":' .. last_seq .. '}'
redis.call('SET', meta_key, meta_json, 'EX', ttl)
redis.call('EXPIRE', stream_key, ttl)
redis.call('EXPIRE', seq_key, ttl)
return 1
"""


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _parse_stream_entry(fields: Any) -> StreamEnvelope | None:
    if not isinstance(fields, dict):
        return None
    raw = fields.get(b"payload") if b"payload" in fields else fields.get("payload")
    if raw is None:
        return None
    try:
        return StreamEnvelope.model_validate(json.loads(_decode_str(raw)))
    except (ValueError, TypeError):
        # Skip malformed stream entries rather than breaking live tailing.
        return None


def _extract_unseen(
    entries: list[tuple[Any, Any]],
    last_id: str,
    cursor: int,
) -> tuple[str, int, list[StreamEnvelope]]:
    """Parse Redis Stream entries newer than `cursor`, returning `(last_id, cursor, envelopes)`."""
    emitted: list[StreamEnvelope] = []
    for entry_id, fields in entries:
        last_id = _decode_str(entry_id)
        env = _parse_stream_entry(fields)
        if env is not None and env.seq > cursor:
            cursor = env.seq
            emitted.append(env)
    return last_id, cursor, emitted


@dataclass
class _MemoryChannel:
    run_id: str
    status: RunLifecycleStatus = "running"
    events: deque[StreamEnvelope] = field(default_factory=deque)
    closed: bool = False
    updated_at: float = field(default_factory=time.monotonic)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)


class MemoryStreamHub:
    """In-process `RunStreamHub` with bounded ring buffer and `asyncio.Condition` fan-out."""

    def __init__(self, *, max_channels: int = 256, max_events_per_run: int = 2000) -> None:
        if max_channels < 1 or max_events_per_run < 10:
            raise ValueError("max_channels must be >= 1 and max_events_per_run >= 10")
        self._max_channels = max_channels
        self._max_events = max_events_per_run
        self._channels: OrderedDict[tuple[str, str], _MemoryChannel] = OrderedDict()
        self._request_runs: OrderedDict[tuple[str, str, str], str] = OrderedDict()

    def _evict_if_needed(self) -> None:
        while len(self._channels) > self._max_channels:
            self._channels.popitem(last=False)

    async def start_run(self, space_id: str, chat_id: str, run_id: str) -> None:
        key = (space_id, chat_id)
        prev = self._channels.get(key)
        if prev is not None and not prev.closed:
            async with prev.cond:
                prev.closed = True
                prev.cond.notify_all()
        self._channels[key] = _MemoryChannel(run_id=run_id, events=deque(maxlen=self._max_events))
        self._channels.move_to_end(key)
        self._evict_if_needed()

    async def publish(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> StreamEnvelope:
        key = (space_id, chat_id)
        ch = self._channels.get(key)
        if ch is None or ch.run_id != run_id:
            ch = _MemoryChannel(run_id=run_id, events=deque(maxlen=self._max_events))
            self._channels[key] = ch
            self._channels.move_to_end(key)
            self._evict_if_needed()

        async with ch.cond:
            next_seq = (ch.events[-1].seq + 1) if ch.events else 1
            env = StreamEnvelope(seq=next_seq, run_id=run_id, type=event_type, data=data)
            ch.events.append(env)
            ch.updated_at = time.monotonic()
            ch.cond.notify_all()
            return env

    async def close(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        *,
        status: RunLifecycleStatus = "completed",
    ) -> None:
        ch = self._channels.get((space_id, chat_id))
        if ch is None or ch.run_id != run_id:
            return
        async with ch.cond:
            ch.status = status
            ch.closed = True
            ch.updated_at = time.monotonic()
            ch.cond.notify_all()

    async def status(self, space_id: str, chat_id: str) -> RunStreamState | None:
        ch = self._channels.get((space_id, chat_id))
        if ch is None:
            return None
        last_seq = ch.events[-1].seq if ch.events else 0
        return RunStreamState(run_id=ch.run_id, status=ch.status, last_seq=last_seq)

    async def subscribe(
        self,
        space_id: str,
        chat_id: str,
        *,
        after_seq: int = 0,
    ) -> AsyncIterator[StreamEnvelope]:
        ch = self._channels.get((space_id, chat_id))
        if ch is None:
            return

        cursor = max(0, after_seq)
        while True:
            async with ch.cond:
                if ch.events and ch.events[-1].seq > cursor:
                    start = max(0, cursor - ch.events[0].seq + 1)
                    pending = list(islice(ch.events, start, None))
                else:
                    pending = []
                if not pending:
                    if ch.closed:
                        return
                    await ch.cond.wait()
                    continue
            for env in pending:
                cursor = env.seq
                yield env

    async def get_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
    ) -> str | None:
        key = (space_id, chat_id, request_id)
        run_id = self._request_runs.get(key)
        if run_id is not None:
            self._request_runs.move_to_end(key)
        return run_id

    async def bind_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
        run_id: str,
    ) -> None:
        key = (space_id, chat_id, request_id)
        self._request_runs[key] = run_id
        self._request_runs.move_to_end(key)
        max_entries = self._max_channels * 4
        while len(self._request_runs) > max_entries:
            self._request_runs.popitem(last=False)


class RedisStreamHub:
    """Distributed `RunStreamHub` backed by Redis Streams (`XADD`/`XRANGE`/`XREAD BLOCK`)."""

    def __init__(
        self,
        redis_client: Any,
        *,
        ttl_seconds: int = 300,
        max_events_per_run: int = 2000,
        block_ms: int = 1000,
        key_prefix: str = "ai:stream",
    ) -> None:
        if ttl_seconds < 30:
            raise ValueError("ttl_seconds must be >= 30")
        self._redis = redis_client
        self._ttl = ttl_seconds
        self._max_events = max_events_per_run
        self._block_ms = max(50, block_ms)
        self._prefix = key_prefix

    def _stream_key(self, space_id: str, chat_id: str) -> str:
        return f"{self._prefix}:{space_id}:{chat_id}:stream"

    def _seq_key(self, space_id: str, chat_id: str) -> str:
        return f"{self._prefix}:{space_id}:{chat_id}:seq"

    def _meta_key(self, space_id: str, chat_id: str) -> str:
        return f"{self._prefix}:{space_id}:{chat_id}:meta"

    def _req_key(self, space_id: str, chat_id: str, request_id: str) -> str:
        return f"{self._prefix}:{space_id}:{chat_id}:req:{request_id}"

    async def start_run(self, space_id: str, chat_id: str, run_id: str) -> None:
        meta = RunStreamState(run_id=run_id, status="running", last_seq=0).model_dump_json()
        try:
            await await_redis(
                self._redis.delete(
                    self._stream_key(space_id, chat_id),
                    self._seq_key(space_id, chat_id),
                )
            )
            await await_redis(self._redis.set(self._meta_key(space_id, chat_id), meta, ex=self._ttl))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream start_run failed: %s", type(exc).__name__)

    def _enqueue_publish(
        self,
        target: Any,
        *,
        seq_key: str,
        stream_key: str,
        meta_key: str,
        payload: dict[str, str],
        meta: str,
    ) -> tuple[Any, ...]:
        return (
            target.expire(seq_key, self._ttl),
            target.xadd(stream_key, payload, maxlen=self._max_events, approximate=True),
            target.expire(stream_key, self._ttl),
            target.set(meta_key, meta, ex=self._ttl),
        )

    async def publish(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> StreamEnvelope:
        stream_key = self._stream_key(space_id, chat_id)
        seq_key = self._seq_key(space_id, chat_id)
        meta_key = self._meta_key(space_id, chat_id)
        try:
            eval_fn = getattr(self._redis, "eval", None)
            if callable(eval_fn):
                raw_seq: Any = await await_redis(
                    eval_fn(
                        _PUBLISH_LUA,
                        3,
                        seq_key,
                        stream_key,
                        meta_key,
                        self._ttl,
                        self._max_events,
                        json.dumps(run_id),
                        json.dumps(event_type),
                        json.dumps(data, separators=(",", ":"), default=str),
                    )
                )
                seq = int(raw_seq)
                return StreamEnvelope(seq=seq, run_id=run_id, type=event_type, data=data)

            seq = int(await await_redis(self._redis.incr(seq_key)))
            env = StreamEnvelope(seq=seq, run_id=run_id, type=event_type, data=data)
            meta = RunStreamState(run_id=run_id, status="running", last_seq=seq).model_dump_json()
            payload = {"seq": str(seq), "payload": env.model_dump_json()}
            pipeline_fn = getattr(self._redis, "pipeline", None)
            if callable(pipeline_fn):
                pipe: Any = pipeline_fn(transaction=False)
                self._enqueue_publish(
                    pipe,
                    seq_key=seq_key,
                    stream_key=stream_key,
                    meta_key=meta_key,
                    payload=payload,
                    meta=meta,
                )
                await await_redis(pipe.execute())
            else:
                for cmd in self._enqueue_publish(
                    self._redis,
                    seq_key=seq_key,
                    stream_key=stream_key,
                    meta_key=meta_key,
                    payload=payload,
                    meta=meta,
                ):
                    await await_redis(cmd)
            return env
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream publish failed: %s", type(exc).__name__)
            return StreamEnvelope(seq=1, run_id=run_id, type=event_type, data=data)

    async def close(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        *,
        status: RunLifecycleStatus = "completed",
    ) -> None:
        meta_key = self._meta_key(space_id, chat_id)
        stream_key = self._stream_key(space_id, chat_id)
        seq_key = self._seq_key(space_id, chat_id)
        try:
            eval_fn = getattr(self._redis, "eval", None)
            if callable(eval_fn):
                await await_redis(
                    eval_fn(
                        _CLOSE_LUA,
                        3,
                        meta_key,
                        stream_key,
                        seq_key,
                        self._ttl,
                        run_id,
                        json.dumps(run_id),
                        json.dumps(status),
                    )
                )
                return

            raw_meta = await await_redis(self._redis.get(meta_key))
            if not raw_meta:
                return
            current = RunStreamState.model_validate(json.loads(_decode_str(raw_meta)))
            if current.run_id != run_id:
                return
            raw_seq = await await_redis(self._redis.get(seq_key))
            last_seq = int(_decode_str(raw_seq)) if raw_seq else 0
            meta = RunStreamState(run_id=run_id, status=status, last_seq=last_seq).model_dump_json()
            await await_redis(self._redis.set(meta_key, meta, ex=self._ttl))
            await await_redis(self._redis.expire(stream_key, self._ttl))
            await await_redis(self._redis.expire(seq_key, self._ttl))
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("Redis stream close failed: %s", type(exc).__name__)

    async def status(self, space_id: str, chat_id: str) -> RunStreamState | None:
        try:
            raw = await await_redis(self._redis.get(self._meta_key(space_id, chat_id)))
            if not raw:
                return None
            return RunStreamState.model_validate(json.loads(_decode_str(raw)))
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("Redis stream status failed: %s", type(exc).__name__)
            return None

    async def subscribe(
        self,
        space_id: str,
        chat_id: str,
        *,
        after_seq: int = 0,
    ) -> AsyncIterator[StreamEnvelope]:
        stream_key = self._stream_key(space_id, chat_id)
        cursor = max(0, after_seq)
        last_id = "0-0"

        try:
            backlog = await await_redis(self._redis.xrange(stream_key, "-", "+")) or []
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream xrange failed: %s", type(exc).__name__)
            return

        last_id, cursor, initial = _extract_unseen(backlog, last_id, cursor)
        for env in initial:
            yield env

        async def _drain_tail() -> list[StreamEnvelope]:
            nonlocal last_id, cursor
            try:
                tail = await await_redis(self._redis.xread({stream_key: last_id}, count=100))
            except (RedisError, OSError, TimeoutError):
                # Best-effort tail drain on closed stream; exit cleanly on read error.
                return []
            drained: list[StreamEnvelope] = []
            for _key, batch in tail or []:
                last_id, cursor, items = _extract_unseen(batch, last_id, cursor)
                drained.extend(items)
            return drained

        state = await self.status(space_id, chat_id)
        if state is None or state.status != "running":
            for env in await _drain_tail():
                yield env
            return

        while True:
            try:
                resp = await await_redis(
                    self._redis.xread({stream_key: last_id}, count=100, block=self._block_ms)
                )
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Redis stream xread failed: %s", type(exc).__name__)
                return

            if resp:
                for _key, batch in resp:
                    last_id, cursor, items = _extract_unseen(batch, last_id, cursor)
                    for env in items:
                        yield env
                continue

            state = await self.status(space_id, chat_id)
            if state is None or state.status != "running":
                for env in await _drain_tail():
                    yield env
                return

    async def get_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
    ) -> str | None:
        try:
            raw = await await_redis(self._redis.get(self._req_key(space_id, chat_id, request_id)))
            return _decode_str(raw) if raw else None
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream get_request_run failed: %s", type(exc).__name__)
            return None

    async def bind_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
        run_id: str,
    ) -> None:
        try:
            await await_redis(
                self._redis.set(
                    self._req_key(space_id, chat_id, request_id),
                    run_id,
                    ex=self._ttl,
                )
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream bind_request_run failed: %s", type(exc).__name__)


def create_stream_hub(
    redis_client: Any | None = None,
    *,
    ttl_seconds: int = 300,
) -> RunStreamHub:
    """Select RedisStreamHub when Redis is configured, otherwise MemoryStreamHub."""
    if redis_client is not None:
        return RedisStreamHub(redis_client, ttl_seconds=ttl_seconds)
    return MemoryStreamHub()


class BackgroundTaskTracker:
    """Tracks detached asyncio tasks and cancels/drains them cleanly on shutdown."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()

    @property
    def active_count(self) -> int:
        return len(self._tasks)

    def track(self, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def shutdown(self, *, drain_timeout_seconds: float = 0.0) -> None:
        if not self._tasks:
            return
        pending = list(self._tasks)
        if drain_timeout_seconds > 0.0:
            _done, still_pending = await asyncio.wait(pending, timeout=drain_timeout_seconds)
            pending = list(still_pending)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
