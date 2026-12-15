"""Termination and round-control node adapters."""

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.pipeline.specialist import SpecialistNodeRunner
from ai.orchestrator.runtime.round import resolve_active_profile
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.control_plane import FanoutMode, ReplanMode
from ai.shared.contracts.workflow.state import WorkflowState


def dispatch_from_coordinator(
    state: WorkflowState,
    *,
    specialist: SpecialistNodeRunner,
    harness: MultiAgentHarness,
    fanout_mode: FanoutMode = "planned",
) -> str | list[Send]:
    """Dispatch coordinator-approved assignments or terminal routes."""
    if state.get("coordination_status") == "blocked":
        return "synthesizer" if state.get("agent_outputs") else "direct_executor"
    return specialist.dispatch(
        state,
        resolve_active_profile(harness, state),
        fanout_mode=fanout_mode,
    )


async def terminate(
    state: WorkflowState,
    config: RunnableConfig,
    *,
    specialist: SpecialistNodeRunner,
    harness: MultiAgentHarness,
) -> dict[str, Any]:
    """Synchronize specialist outputs at the end of an execution round."""
    return specialist.terminate_round(state, resolve_active_profile(harness, state, config))


def route_after_round(
    state: WorkflowState,
    *,
    specialist: SpecialistNodeRunner,
    harness: MultiAgentHarness,
    replan_mode: ReplanMode = "enabled",
) -> str:
    """Choose another planning round or synthesis after specialist execution."""
    return specialist.route_after_round(
        state,
        resolve_active_profile(harness, state),
        replan_mode=replan_mode,
    )


def route_after_validation(state: WorkflowState, *, registry: AgentRegistry) -> str:
    """Return to planning only when validation requests self-correction."""
    if not registry.is_empty and str(state.get("verification_feedback") or "").strip():
        return "planner"
    return "end"


__all__ = [
    "dispatch_from_coordinator",
    "route_after_round",
    "route_after_validation",
    "terminate",
]
