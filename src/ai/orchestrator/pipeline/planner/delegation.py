"""Translate supervisor routing decisions into executable delegation plans."""

from __future__ import annotations

from ai.orchestrator.contracts.delegation_plan import DelegationPlan, DelegationTask
from ai.shared.contracts.routing.decision import RouteDecision


def build_delegation_plan(
    decision: RouteDecision,
    *,
    objective: str,
) -> DelegationPlan | None:
    """Build a validated plan from a delegate decision, or return none for direct turns."""
    if decision.mode != "delegate" or not decision.targets:
        return None

    tasks = tuple(
        DelegationTask(
            task_id=target.task_id or f"{target.agent}-task-{index}",
            department=target.agent,
            instruction=target.instruction,
            read_scopes=target.source_ids,
            write_scopes=target.target_urls,
        )
        for index, target in enumerate(decision.targets, start=1)
    )
    topology = "sequential" if len(decision.planned_stages) > 1 else "parallel"
    return DelegationPlan(
        objective=objective,
        tasks=tasks,
        topology=topology,
        completion_criteria=(decision.plan_summary or "Complete the delegated tasks",),
        risk_level=decision.risk_level,
        requires_approval=decision.requires_approval,
    )


__all__ = ["build_delegation_plan"]
