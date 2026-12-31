"""Execution-round bookkeeping: targets, completion, and synchronized outputs."""

from __future__ import annotations

from typing import Any, Literal

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.context.update import apply_context_updates
from ai.orchestrator.handoff.pipeline import record_round
from ai.orchestrator.runtime import RuntimeController, coerce_runtime_snapshot
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.routing.delegation import DelegationPlan
from ai.shared.contracts.workflow.state import WorkflowState

CompletionStatus = Literal["complete", "pending", "failed"]

runtime_controller = RuntimeController()


def planned_targets(state: WorkflowState) -> tuple[AgentTaskAssignment, ...]:
    raw_plan = state.get("delegation_plan")
    if raw_plan:
        plan = DelegationPlan.model_validate(raw_plan)
        return tuple(
            AgentTaskAssignment(
                agent=task.department, instruction=task.instruction, task_id=task.task_id,
                source_ids=task.read_scopes, target_urls=task.write_scopes,
            )
            for task in plan.tasks
        )
    decision = state.get("routing_decision")
    if decision is None or decision.mode != "agent":
        return ()
    return decision.targets


def plan_completion_status(plan: DelegationPlan, outputs: tuple[AgentResult, ...] | list[AgentResult]) -> CompletionStatus:
    by_task = {output.task_id: output for output in outputs if output.task_id}
    if any(by_task.get(task.task_id) is not None and by_task[task.task_id].status == "error" for task in plan.tasks):
        return "failed"
    if all(task.task_id in by_task and by_task[task.task_id].status == "ok" for task in plan.tasks):
        return "complete"
    return "pending"


def state_plan_completion_status(state: WorkflowState) -> CompletionStatus | None:
    raw_plan = state.get("delegation_plan")
    if not raw_plan:
        return None
    return plan_completion_status(DelegationPlan.model_validate(raw_plan), state.get("agent_outputs") or ())


def record_round_updates(
    state: WorkflowState, *, profile: HarnessProfile, harness: MultiAgentHarness, registry: AgentRegistry
) -> dict[str, Any]:
    new_entries = record_round(
        state.get("agent_outputs") or (), existing=state.get("blackboard") or (),
        round_index=int(state.get("round_count", 1)), registry=registry,
        enabled=profile.handoff_blackboard,
    )
    decision = state.get("routing_decision")
    scrubbed_total = 0
    if decision is not None and profile.scope_airgap:
        air_gapped = sum(1 for target in decision.targets if (spec := registry.get(target.agent)) is not None and spec.air_gapped)
        if air_gapped:
            _, per_worker = harness.project_worker_context(state.get("context"), target_is_air_gapped=True, airgap_enabled=True)
            scrubbed_total = per_worker * air_gapped
    projected_ids = sum(sum(len(v) for v in entry.verified_ids.values()) for entry in new_entries)
    outputs = state.get("agent_outputs") or ()
    updates: dict[str, Any] = {"context": apply_context_updates(
        state.get("context"), {"extensions": {
            "last_completed_round": int(state.get("round_count", 1)),
            "last_completed_agents": tuple(output.agent for output in outputs[-8:]),
            "last_blackboard_entry_ids": tuple(entry.entry_id for entry in new_entries[-8:]),
        }}, source="orchestrator.round")}
    if new_entries:
        updates["blackboard"] = new_entries
    if new_entries or scrubbed_total:
        updates["harness_telemetry"] = HarnessTelemetry(
            blackboard_entries_recorded=len(new_entries), blackboard_ids_projected=projected_ids,
            airgap_keys_scrubbed=scrubbed_total,
        )
    snapshot = state.get("runtime_snapshot")
    if snapshot is not None:
        current = coerce_runtime_snapshot(snapshot)
        for phase in ("running", "collecting", "round_completed"):
            current, event = runtime_controller.advance(
                current, run_id=current.run_id, phase=phase,
                sequence=len(state.get("runtime_events") or ()) + len(updates.get("runtime_events", ())) + 1,
                round_index=int(state.get("round_count", 1)),
                reason="specialist round synchronized" if phase == "round_completed" else "specialist round progressed",
            )
            updates.setdefault("runtime_events", []).append(event)
        updates["runtime_snapshot"] = current
    return updates


__all__ = ["CompletionStatus", "plan_completion_status", "planned_targets", "record_round_updates", "state_plan_completion_status"]
