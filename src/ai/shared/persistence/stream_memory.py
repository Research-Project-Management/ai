"""In-process `RunStreamHub` backed by bounded ring buffers and `asyncio.Condition`."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

from ai.shared.contracts.stream import (
    RunLifecycleStatus,
    RunStreamState,
    StreamCursorExpiredError,
    StreamEnvelope,
    StreamUnavailableError,
)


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

    async def _evict_if_needed(self) -> None:
        """Evict only settled channels and wake their subscribers before removal."""
        while len(self._channels) > self._max_channels:
            victim_key = next(
                (key for key, channel in self._channels.items() if channel.closed),
                None,
            )
            if victim_key is None:
                # Active channels are bounded by the run bulkhead; retaining them is
                # safer than orphaning a live SSE subscriber.
                return
            victim = self._channels.pop(victim_key)
            async with victim.cond:
                victim.closed = True
                victim.cond.notify_all()

    async def start_run(self, space_id: str, chat_id: str, run_id: str) -> None:
        key = (space_id, chat_id)
        prev = self._channels.get(key)
        if prev is not None and not prev.closed:
            async with prev.cond:
                prev.closed = True
                prev.cond.notify_all()
        self._channels[key] = _MemoryChannel(run_id=run_id, events=deque(maxlen=self._max_events))
        self._channels.move_to_end(key)
        await self._evict_if_needed()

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
        if ch is not None and ch.run_id != run_id:
            raise StreamUnavailableError(
                f"Run '{run_id}' no longer owns stream ({space_id}, {chat_id})."
            )
        if ch is not None and ch.closed:
            raise StreamUnavailableError(f"Run '{run_id}' stream is already closed.")
        if ch is None:
            ch = _MemoryChannel(run_id=run_id, events=deque(maxlen=self._max_events))
            self._channels[key] = ch
            self._channels.move_to_end(key)
            await self._evict_if_needed()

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
        oldest_seq = ch.events[0].seq if ch.events else 0
        return RunStreamState(
            run_id=ch.run_id,
            status=ch.status,
            last_seq=last_seq,
            oldest_seq=oldest_seq,
        )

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
        if ch.events and cursor < ch.events[0].seq - 1:
            raise StreamCursorExpiredError(
                requested_seq=cursor,
                oldest_seq=ch.events[0].seq,
            )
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

    async def claim_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
        run_id: str,
    ) -> bool:
        key = (space_id, chat_id, request_id)
        if key in self._request_runs:
            return False
        self._request_runs[key] = run_id
        self._request_runs.move_to_end(key)
        return True


__all__ = ["MemoryStreamHub"]
