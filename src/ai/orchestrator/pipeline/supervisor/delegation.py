"""Materialize supervisor routing decisions into executable delegation plans."""

from __future__ import annotations

from collections.abc import Sequence

from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.delegation import DelegationPlan, DelegationRequest, DelegationTask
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


def intake_handoff_requests(
    entries: Sequence[BlackboardEntry],
    *,
    registry: AgentRegistry,
) -> tuple[DelegationRequest, ...]:
    """Accept unique, registered follow-up proposals for supervisor review."""
    accepted: list[DelegationRequest] = []
    seen: set[str] = set()
    for entry in entries:
        for request in entry.delegation_requests:
            # A completed parent is the normal source of a follow-up request.
            # Loop prevention is handled by request_id and the execution round guard.
            if request.request_id in seen:
                continue
            if registry.get(request.target_agent) is None:
                continue
            seen.add(request.request_id)
            accepted.append(request)
    return tuple(sorted(accepted, key=lambda item: (-item.priority, item.request_id)))


def apply_required_requests(
    decision: RouteDecision,
    requests: Sequence[DelegationRequest],
) -> RouteDecision:
    """Merge mandatory handoff proposals into the supervisor route decision."""
    required = [request for request in requests if request.required]
    if not required:
        return decision
    existing = {target.agent for target in decision.targets}
    additions = tuple(
        AgentTaskAssignment(
            agent=request.target_agent,
            instruction=f"{request.objective}\nReason: {request.reason}",
            task_id=request.request_id,
            source_ids=request.read_scopes,
            target_urls=request.write_scopes,
        )
        for request in required
        if request.target_agent not in existing
    )
    if not additions:
        return decision
    return decision.model_copy(
        update={
            "mode": "agent",
            "targets": (*decision.targets, *additions),
            "needs_followup": True,
            "reasoning": (
                f"{decision.reasoning}; mandatory handoff delegation "
                f"requests accepted: {len(additions)}"
            ).strip("; "),
        }
    )


__all__ = ["apply_required_requests", "build_delegation_plan", "intake_handoff_requests"]
