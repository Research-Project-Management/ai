"""Round lifecycle, delegation plan materialization, target dispatch, and completion tracking."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.context.updates import apply_context_updates
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.delegation import DelegationPlan, DelegationTask
from ai.shared.contracts.routing.topology import infer_topology
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.workflow.runtime import advance_runtime, coerce_runtime_snapshot

CompletionStatus = Literal["complete", "pending", "failed"]


def resolve_active_profile(
    harness: MultiAgentHarness,
    state: WorkflowState,
    config: RunnableConfig | None = None,
) -> HarnessProfile:
    """Resolve the effective harness profile from runtime config or persisted state."""
    if config is not None:
        return harness.resolve_profile(config)
    stored = state.get("harness_profile")
    if isinstance(stored, HarnessProfile):
        return stored
    if isinstance(stored, dict):
        return HarnessProfile.model_validate(stored)
    return harness.default_profile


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
    topology = infer_topology(
        mode=decision.mode,
        targets=decision.targets,
        planned_stages=decision.planned_stages,
    )
    return DelegationPlan(
        objective=objective,
        tasks=tasks,
        topology=topology,
        completion_criteria=(decision.plan_summary or "Complete the delegated tasks",),
        risk_level=decision.risk_level,
        requires_approval=decision.requires_approval,
    )


def planned_targets(state: WorkflowState) -> tuple[AgentTaskAssignment, ...]:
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


def plan_completion_status(
    plan: DelegationPlan,
    outputs: tuple[AgentResult, ...] | list[AgentResult],
) -> CompletionStatus:
    """Classify a plan from task-level outputs without invoking an LLM or tools."""
    by_task = {output.task_id: output for output in outputs if output.task_id}
    if any(
        by_task.get(task.task_id, None) is not None and by_task[task.task_id].status == "error"
        for task in plan.tasks
    ):
        return "failed"
    if all(task.task_id in by_task and by_task[task.task_id].status == "ok" for task in plan.tasks):
        return "complete"
    return "pending"


def state_plan_completion_status(state: WorkflowState) -> CompletionStatus | None:
    """Classify the active serialized plan, returning none when no plan is active."""
    raw_plan = state.get("delegation_plan")
    if not raw_plan:
        return None
    plan = DelegationPlan.model_validate(raw_plan)
    return plan_completion_status(plan, state.get("agent_outputs") or ())


def record_round_updates(
    state: WorkflowState,
    *,
    profile: HarnessProfile,
    harness: MultiAgentHarness,
    registry: AgentRegistry,
) -> dict[str, Any]:
    """Record blackboard entries and air-gap telemetry after specialist completion."""
    new_entries = harness.record_round_blackboard(
        state.get("agent_outputs") or (),
        existing_entries=state.get("blackboard") or (),
        round_index=int(state.get("round_count", 1)),
        registry=registry,
        blackboard_enabled=profile.handoff_blackboard,
    )
    decision = state.get("routing_decision")
    scrubbed_total = 0
    if decision is not None and profile.scope_airgap:
        air_gapped_dispatched = sum(
            1
            for target in decision.targets
            if (spec := registry.get(target.agent)) is not None and spec.air_gapped
        )
        if air_gapped_dispatched > 0:
            _, per_worker_scrubbed = harness.project_worker_context(
                state.get("context"),
                target_is_air_gapped=True,
                airgap_enabled=True,
            )
            scrubbed_total = per_worker_scrubbed * air_gapped_dispatched

    projected_ids = sum(sum(len(v) for v in entry.verified_ids.values()) for entry in new_entries)
    updates: dict[str, Any] = {}
    outputs = state.get("agent_outputs") or ()
    updates["context"] = apply_context_updates(
        state.get("context"),
        {
            "extensions": {
                "last_completed_round": int(state.get("round_count", 1)),
                "last_completed_agents": tuple(output.agent for output in outputs[-8:]),
                "last_blackboard_entry_ids": tuple(entry.entry_id for entry in new_entries[-8:]),
            }
        },
        source="orchestrator.round",
    )
    if new_entries:
        updates["blackboard"] = new_entries
    if new_entries or scrubbed_total > 0:
        updates["harness_telemetry"] = HarnessTelemetry(
            blackboard_entries_recorded=len(new_entries),
            blackboard_ids_projected=projected_ids,
            airgap_keys_scrubbed=scrubbed_total,
        )
    snapshot = state.get("runtime_snapshot")
    if snapshot is not None:
        current = coerce_runtime_snapshot(snapshot)
        for phase in ("running", "collecting", "round_completed"):
            current, event = advance_runtime(
                current,
                run_id=current.run_id,
                phase=phase,
                sequence=len(state.get("runtime_events") or ())
                + len(updates.get("runtime_events", ()))
                + 1,
                round_index=int(state.get("round_count", 1)),
                reason="specialist round synchronized"
                if phase == "round_completed"
                else "specialist round progressed",
            )
            updates.setdefault("runtime_events", []).append(event)
        updates["runtime_snapshot"] = current
    return updates


__all__ = [
    "CompletionStatus",
    "build_delegation_plan",
    "plan_completion_status",
    "planned_targets",
    "record_round_updates",
    "resolve_active_profile",
    "state_plan_completion_status",
]
