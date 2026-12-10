"""Pure runtime dispatch planning for specialist tasks."""

from __future__ import annotations

from ai.orchestrator.contracts.delegation import DelegationPlan
from ai.shared.contracts.agent_spec import AgentTaskAssignment, RootState


def planned_targets(state: RootState) -> tuple[AgentTaskAssignment, ...]:
    """Return validated specialist assignments from the active delegation plan."""
    raw_plan = state.get("delegation_plan")
    if raw_plan:
        plan = DelegationPlan.model_validate(raw_plan)
        return tuple(
            AgentTaskAssignment(
                agent=task.department,
                instruction=task.instruction,
                task_id=task.task_id,
                source_ids=task.read_scopes,
                target_urls=task.write_scopes,
            )
            for task in plan.tasks
        )

    decision = state.get("routing_decision")
    if decision is None or decision.mode != "delegate":
        return ()
    return decision.targets


__all__ = ["planned_targets"]
