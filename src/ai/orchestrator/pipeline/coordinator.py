"""Deterministic coordination of planner output before agent dispatch."""

from __future__ import annotations

from ai.shared.contracts.control_plane import CoordinatorMode
from ai.shared.contracts.routing.delegation import DelegationPlan
from ai.shared.contracts.workflow.state import CoordinationStatus, WorkflowState


def coordinate(
    state: WorkflowState,
    *,
    mode: CoordinatorMode = "validated",
) -> dict[str, CoordinationStatus]:
    """Validate the current plan and publish whether dispatch may proceed."""
    decision = state.get("routing_decision")
    if decision is None or decision.mode != "delegate":
        return {"coordination_status": "bypass"}

    raw_plan = state.get("delegation_plan")
    if mode == "pass_through":
        return {"coordination_status": "ready" if raw_plan else "blocked"}
    if not raw_plan:
        return {"coordination_status": "blocked"}

    DelegationPlan.model_validate(raw_plan)
    return {"coordination_status": "ready"}


__all__ = ["CoordinationStatus", "coordinate"]
