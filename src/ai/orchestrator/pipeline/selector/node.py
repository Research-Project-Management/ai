"""Graph node adapters for route selection and delegation-plan materialization."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.pipeline.planner.delegation import build_delegation_plan
from ai.orchestrator.pipeline.planner.query import latest_user_query
from ai.orchestrator.pipeline.selector.routing import select_deterministic_route
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.workflow.state import WorkflowState


def select(
    *,
    state: WorkflowState,
    config: RunnableConfig,
    harness: Any,
    registry: AgentRegistry,
    profile: HarnessProfile,
) -> dict[str, Any]:
    """Select a deterministic route before the LLM planner runs."""
    return select_deterministic_route(
        state=state,
        config=config,
        harness=harness,
        registry=registry,
        profile=profile,
    )


def materialize_plan(state: WorkflowState) -> dict[str, Any]:
    """Materialize the selected route as a delegation plan."""
    decision = state.get("routing_decision")
    if decision is None:
        return {}
    plan = build_delegation_plan(
        decision,
        objective=latest_user_query(state.get("messages", [])),
    )
    return {"delegation_plan": plan.model_dump(mode="json") if plan else None}


__all__ = ["materialize_plan", "select"]
