"""Detached asyncio background task tracker with bounded drain on shutdown."""

from __future__ import annotations

import asyncio
from typing import Any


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


__all__ = ["BackgroundTaskTracker"]
