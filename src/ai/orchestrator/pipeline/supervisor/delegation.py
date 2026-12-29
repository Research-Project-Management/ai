"""Materialize supervisor routing decisions into executable delegation plans."""

from __future__ import annotations

from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.delegation import DelegationPlan, DelegationTask
from ai.shared.contracts.routing.topology import infer_topology


def build_delegation_plan(decision: RouteDecision, *, objective: str) -> DelegationPlan | None:
    if decision.mode != "agent" or not decision.targets:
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
    return DelegationPlan(
        objective=objective,
        tasks=tasks,
        topology=infer_topology(
            mode=decision.mode,
            targets=decision.targets,
            planned_stages=decision.planned_stages,
        ),
        completion_criteria=(decision.plan_summary or "Complete the delegated tasks",),
        risk_level=decision.risk_level,
        requires_approval=decision.requires_approval,
    )


__all__ = ["build_delegation_plan"]
