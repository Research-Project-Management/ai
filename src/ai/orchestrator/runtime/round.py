"""Round completion bookkeeping for specialist execution."""

from __future__ import annotations

from typing import Any

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.context.updates import apply_context_updates
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.workflow.runtime import advance_runtime, coerce_runtime_snapshot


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
                sequence=len(state.get("runtime_events") or ()) + len(updates.get("runtime_events", ())) + 1,
                round_index=int(state.get("round_count", 1)),
                reason="specialist round synchronized" if phase == "round_completed" else "specialist round progressed",
            )
            updates.setdefault("runtime_events", []).append(event)
        updates["runtime_snapshot"] = current
    return updates


__all__ = ["record_round_updates"]
