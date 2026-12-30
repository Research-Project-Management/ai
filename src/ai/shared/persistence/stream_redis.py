"""Distributed `RunStreamHub` backed by Redis Streams (`XADD`/`XRANGE`/`XREAD BLOCK`)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from redis.exceptions import RedisError

from ai.shared.contracts.stream import (
    RunLifecycleStatus,
    RunStreamState,
    StreamCursorExpiredError,
    StreamEnvelope,
    StreamUnavailableError,
)
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)

_READ_BATCH_SIZE = 100

_PUBLISH_LUA = """
local seq_key = KEYS[1]
local stream_key = KEYS[2]
local meta_key = KEYS[3]
local ttl = tonumber(ARGV[1])
local max_events = tonumber(ARGV[2])
local run_id_json = ARGV[3]
local event_type_json = ARGV[4]
local data_json = ARGV[5]

local raw_meta = redis.call('GET', meta_key)
if raw_meta then
  if string.find(raw_meta, '"run_id":' .. run_id_json, 1, true) == nil then
    return 0
  end
end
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
            await await_redis(
                self._redis.set(self._meta_key(space_id, chat_id), meta, ex=self._ttl)
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream start_run failed: %s", type(exc).__name__)
            raise StreamUnavailableError("Event stream store is temporarily unavailable.") from exc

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
                if seq <= 0:
                    raise StreamUnavailableError(
                        "Event stream rejected a stale run publisher."
                    )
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
            raise StreamUnavailableError("Event stream store is temporarily unavailable.") from exc

    async def _close_once(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        *,
        status: RunLifecycleStatus,
    ) -> None:
        meta_key = self._meta_key(space_id, chat_id)
        stream_key = self._stream_key(space_id, chat_id)
        seq_key = self._seq_key(space_id, chat_id)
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

    async def close(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        *,
        status: RunLifecycleStatus = "completed",
    ) -> None:
        for attempt in range(2):
            try:
                await self._close_once(space_id, chat_id, run_id, status=status)
                return
            except (RedisError, OSError, TimeoutError) as exc:
                if attempt == 0:
                    await asyncio.sleep(0.02)
                    continue
                logger.warning("Redis stream close failed after retry: %s", type(exc).__name__)
            except ValueError as exc:
                logger.warning("Redis stream close failed: %s", type(exc).__name__)
                return

    async def status(self, space_id: str, chat_id: str) -> RunStreamState | None:
        try:
            raw = await await_redis(self._redis.get(self._meta_key(space_id, chat_id)))
            if not raw:
                return None
            state = RunStreamState.model_validate(json.loads(_decode_str(raw)))
            entries = (
                await await_redis(
                    self._redis.xrange(
                        self._stream_key(space_id, chat_id), "-", "+", count=1
                    )
                )
                or []
            )
            oldest = next(
                (env.seq for _entry_id, fields in entries if (env := _parse_stream_entry(fields))),
                0,
            )
            return state.model_copy(update={"oldest_seq": oldest})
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
        oldest = next(
            (env.seq for _entry_id, fields in backlog if (env := _parse_stream_entry(fields))),
            0,
        )
        if oldest and cursor < oldest - 1:
            raise StreamCursorExpiredError(requested_seq=cursor, oldest_seq=oldest)
        for env in initial:
            yield env

        async def _drain_tail() -> list[StreamEnvelope]:
            nonlocal last_id, cursor
            drained: list[StreamEnvelope] = []
            while True:
                try:
                    tail = await await_redis(
                        self._redis.xread({stream_key: last_id}, count=_READ_BATCH_SIZE)
                    )
                except (RedisError, OSError, TimeoutError):
                    # Best-effort tail drain on closed stream; exit cleanly on read error.
                    break
                if not tail:
                    break
                batch_entries = 0
                for _key, batch in tail:
                    batch_entries += len(batch)
                    last_id, cursor, items = _extract_unseen(batch, last_id, cursor)
                    drained.extend(items)
                if batch_entries < _READ_BATCH_SIZE:
                    break
            return drained

        state = await self.status(space_id, chat_id)
        if state is None or state.status != "running":
            for env in await _drain_tail():
                yield env
            return

        while True:
            try:
                resp = await await_redis(
                    self._redis.xread(
                        {stream_key: last_id},
                        count=_READ_BATCH_SIZE,
                        block=self._block_ms,
                    )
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

    async def claim_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
        run_id: str,
    ) -> bool:
        try:
            result = await await_redis(
                self._redis.set(
                    self._req_key(space_id, chat_id, request_id),
                    run_id,
                    ex=self._ttl,
                    nx=True,
                )
            )
            return bool(result)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis stream claim_request_run failed: %s", type(exc).__name__)
            raise StreamUnavailableError(
                "Idempotency store is temporarily unavailable."
            ) from exc


__all__ = ["RedisStreamHub"]
