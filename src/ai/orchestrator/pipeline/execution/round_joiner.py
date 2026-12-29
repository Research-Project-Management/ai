"""Termination and round-control node adapters."""

from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.pipeline.execution.agent_runner import AgentRunner
from ai.orchestrator.pipeline.execution.profile import resolve_active_profile
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.control_plane import ReplanMode
from ai.shared.contracts.workflow.state import WorkflowState


async def join_round(
    state: WorkflowState,
    config: RunnableConfig,
    *,
    agent_runner: AgentRunner,
    harness: MultiAgentHarness,
    replan_mode: ReplanMode = "enabled",
) -> dict[str, Any]:
    """Join specialist outputs at the end of an execution round."""
    updates = agent_runner.terminate_round(state, resolve_active_profile(harness, state, config))
    next_phase = agent_runner.route_after_round(
        cast(WorkflowState, {**state, **updates}),
        resolve_active_profile(harness, state),
        replan_mode=replan_mode,
    )
    return {**updates, "execution_next": next_phase}


def route_after_round(
    state: WorkflowState,
    *,
    agent_runner: AgentRunner,
    harness: MultiAgentHarness,
    replan_mode: ReplanMode = "enabled",
) -> str:
    """Choose another planning round or synthesis after specialist execution."""
    return agent_runner.route_after_round(
        state,
        resolve_active_profile(harness, state),
        replan_mode=replan_mode,
    )


def route_after_validation(state: WorkflowState, *, registry: AgentRegistry) -> str:
    """Return to supervisor only when validation requests self-correction."""
    if not registry.is_empty and str(state.get("verification_feedback") or "").strip():
        return "supervisor"
    return "end"


__all__ = [
    "route_after_round",
    "route_after_validation",
    "join_round",
]
