"""Round completion bookkeeping for specialist execution."""

from __future__ import annotations

from typing import Any

from ai.harness.engine import MultiAgentHarness
from ai.shared.contracts.agent_spec import RootState
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.orchestration import AgentRegistry


def record_round_updates(
    state: RootState,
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
    if new_entries:
        updates["blackboard"] = new_entries
    if new_entries or scrubbed_total > 0:
        updates["harness_telemetry"] = HarnessTelemetry(
            blackboard_entries_recorded=len(new_entries),
            blackboard_ids_projected=projected_ids,
            airgap_keys_scrubbed=scrubbed_total,
        )
    return updates


__all__ = ["record_round_updates"]
