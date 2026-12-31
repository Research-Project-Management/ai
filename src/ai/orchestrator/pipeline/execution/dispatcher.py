"""Dispatch approved plans into direct or specialist execution."""

from __future__ import annotations

from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.pipeline.execution.agent_runner import AgentRunner
from ai.orchestrator.pipeline.execution.profile import resolve_active_profile
from ai.orchestrator.runtime import RuntimeController
from ai.shared.contracts.control_plane import FanoutMode
from ai.shared.contracts.routing.execution import ExecutionRoute
from ai.shared.contracts.workflow.state import WorkflowState

runtime_controller = RuntimeController()


class ExecutionDispatcher:
    """Own the seam between supervisor decisions and executable work.

    The supervisor may plan and route, but it does not execute tools or agents.
    This dispatcher is the only root-level adapter that turns an approved
    coordination state into a direct route or LangGraph ``Send`` workers.
    """

    def __init__(self, *, agent_runner: AgentRunner, harness: MultiAgentHarness) -> None:
        self._agent_runner = agent_runner
        self._harness = harness

    def dispatch(
        self,
        state: WorkflowState,
        *,
        fanout_mode: FanoutMode = "planned",
    ) -> str | list[Send]:
        """Dispatch one supervisor-approved execution decision."""
        route = ExecutionRoute.from_decision(
            state.get("routing_decision"),
            blocked=state.get("coordination_status") == "blocked",
            has_outputs=bool(state.get("agent_outputs")),
        )
        if route.status == "blocked":
            return "synthesizer" if route.mode == "agent" else "answer"
        if route.mode == "answer":
            return "answer"
        profile = resolve_active_profile(self._harness, state)
        return self._agent_runner.dispatch(state, profile, fanout_mode=fanout_mode)

    async def prepare(self, state: WorkflowState) -> dict[str, object]:
        """Mark the approved plan as entering execution before dispatching work."""
        snapshot = state.get("runtime_snapshot")
        if snapshot is None:
            return {}
        next_snapshot, event = runtime_controller.advance(
            snapshot,
            run_id=snapshot.run_id,
            phase="running",
            sequence=len(state.get("runtime_events") or ()) + 1,
            round_index=int(state.get("round_count", 0)),
            reason="supervisor approved an execution plan",
        )
        return {"runtime_snapshot": next_snapshot, "runtime_events": [event]}


__all__ = ["ExecutionDispatcher"]
