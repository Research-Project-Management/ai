"""Decoupled background graph runner publishing sequenced events into `RunStreamHub`."""

from __future__ import annotations

import asyncio
import logging
import secrets
from typing import Any

from fastapi import HTTPException, status

from ai.api.sse import RunSpec, iter_graph_events
from ai.shared.contracts.stream import (
    RunLifecycleStatus,
    RunStreamHub,
    StreamUnavailableError,
)
from ai.shared.resilience.task_tracker import BackgroundTaskTracker

logger = logging.getLogger(__name__)

_TERMINAL_STATUS_MAP: dict[str, RunLifecycleStatus] = {
    "run.cancelled": "cancelled",
    "hitl.interrupted": "interrupted",
    "run.error": "error",
    "run.finished": "completed",
}


async def _release_spec_slots(spec: RunSpec) -> None:
    try:
        if spec.concurrency_permit is not None:
            await spec.concurrency_permit.release()
    finally:
        if spec.lease is not None:
            await spec.lease.release()


class BackgroundRunRunner:
    """Runs LangGraph executions independently of client HTTP sockets."""

    def __init__(self, tasks: BackgroundTaskTracker | None = None) -> None:
        self._tasks = tasks or BackgroundTaskTracker()

    async def start(
        self,
        *,
        hub: RunStreamHub,
        spec: RunSpec | None = None,
        **kwargs: Any,
    ) -> str:
        """Initialize the hub channel, spawn a detached run, and return its `run_id`."""
        active_spec = spec if spec is not None else RunSpec(**kwargs)
        run_id = f"run_{secrets.token_hex(8)}"
        try:
            await hub.start_run(active_spec.space_id, active_spec.chat_id, run_id)
            task = asyncio.create_task(self._execute(run_id=run_id, hub=hub, spec=active_spec))
        except StreamUnavailableError as exc:
            await _release_spec_slots(active_spec)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "stream_unavailable",
                    "message": "Event stream store is temporarily unavailable. Please retry.",
                },
            ) from exc
        except BaseException:
            await _release_spec_slots(active_spec)
            raise
        self._tasks.track(task)
        return run_id

    async def _execute(self, *, run_id: str, hub: RunStreamHub, spec: RunSpec) -> None:
        final_status: RunLifecycleStatus = "completed"
        try:
            async for ev_type, data in iter_graph_events(spec):
                if ev_type in _TERMINAL_STATUS_MAP:
                    final_status = _TERMINAL_STATUS_MAP[ev_type]
                await hub.publish(spec.space_id, spec.chat_id, run_id, ev_type, data)
        except asyncio.CancelledError:
            final_status = "cancelled"
            raise
        except Exception as exc:
            logger.exception("Detached run %s failed unexpectedly: %s", run_id, exc)
            final_status = "error"
        finally:
            await hub.close(spec.space_id, spec.chat_id, run_id, status=final_status)

    async def shutdown(self) -> None:
        """Cancel and drain any active background runs on application shutdown."""
        await self._tasks.shutdown()
