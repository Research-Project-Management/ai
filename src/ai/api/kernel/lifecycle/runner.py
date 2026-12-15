"""Decoupled background graph runner publishing sequenced events into `RunStreamHub`."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import replace
from typing import Any

from fastapi import HTTPException, status

from ai.api.kernel.streaming.sse import RunSpec, iter_graph_events
from ai.harness.governance.signals import ControlSignal, RunControlBus
from ai.harness.verification.trace import RunTraceRecorder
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
        control_bus = RunControlBus()
        trace = RunTraceRecorder(run_id=run_id)
        agent_started_at: dict[str, float] = {}
        run_spec = replace(
            spec,
            run_config={**spec.run_config, "run_id": run_id},
            trace_recorder=trace,
        )
        try:
            async for ev_type, data in iter_graph_events(run_spec):
                if ev_type in _TERMINAL_STATUS_MAP:
                    final_status = _TERMINAL_STATUS_MAP[ev_type]
                if ev_type == "agent.started":
                    agent = str(data.get("agent") or "unknown")
                    agent_started_at[agent] = time.perf_counter()
                elif ev_type == "agent.finished":
                    agent = str(data.get("agent") or "unknown")
                    started_at = agent_started_at.pop(agent, time.perf_counter())
                    elapsed_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
                    trace.record_span(
                        agent=agent,
                        round_index=0,
                        operation="invoke_agent",
                        status=str(data.get("status") or "ok"),
                        latency_ms=elapsed_ms,
                        note=str(data.get("error_code") or data.get("stop_reason") or ""),
                    )
                if ev_type == "run.cancelled" and not control_bus.is_halted:
                    control_bus.emit(
                        ControlSignal(kind="cancel", reason="run cancelled", source="runner")
                    )
                    trace.record_halt("run.cancelled")
                elif ev_type == "run.error" and not trace.halt_reason:
                    trace.record_halt(str(data.get("message") or "run.error"))
                await hub.publish(spec.space_id, spec.chat_id, run_id, ev_type, data)
        except asyncio.CancelledError:
            if not control_bus.is_halted:
                control_bus.emit(
                    ControlSignal(kind="cancel", reason="task cancelled", source="runner")
                )
                trace.record_halt("asyncio.CancelledError")
            final_status = "cancelled"
            raise
        except Exception as exc:
            logger.exception("Detached run %s failed unexpectedly: %s", run_id, exc)
            trace.record_halt(str(exc))
            final_status = "error"
        finally:
            logger.debug("Run trace summary: %s", trace.summary())
            await hub.close(spec.space_id, spec.chat_id, run_id, status=final_status)

    async def shutdown(self) -> None:
        """Cancel and drain any active background runs on application shutdown."""
        await self._tasks.shutdown()
