"""Single orchestrator seam for building, projecting, and recording handoffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.orchestrator.handoff.build import build_entries
from ai.orchestrator.handoff.record import update_ledger
from ai.orchestrator.handoff.render import render_ledger, render_round
from ai.orchestrator.handoff.scope import count_verified_ids, visible_entries, visible_ledger
from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.routing.delegation import DelegationRequest


def record_round(
    outputs: Sequence[AgentResult],
    *,
    existing: Sequence[BlackboardEntry],
    round_index: int,
    registry: AgentRegistry,
    enabled: bool,
) -> list[BlackboardEntry]:
    """Record only newly completed outputs as round handoff entries."""
    if not enabled or len(outputs) <= len(existing):
        return []
    air_gapped = frozenset(
        definition.name for definition in registry.definitions if definition.air_gapped
    )
    return build_entries(
        outputs,
        round_index=round_index,
        air_gapped_agents=air_gapped,
        start_offset=len(existing),
    )


def build_worker_handoff(
    entries: Sequence[BlackboardEntry],
    *,
    target_is_air_gapped: bool,
    include_prose: bool,
    enabled: bool,
    airgap_enabled: bool,
) -> tuple[str, int]:
    """Project a bounded round handoff for one target agent."""
    if not enabled or not entries:
        return "", 0
    visible = visible_entries(
        entries,
        target_is_air_gapped=target_is_air_gapped,
        airgap_enabled=airgap_enabled,
    )
    projected_ids = count_verified_ids(visible)
    text = render_round(
        visible,
        target_is_air_gapped=False,
        include_prose=include_prose,
    )
    return text, (projected_ids if text else 0)


def build_delegation_requests(
    entries: Sequence[BlackboardEntry],
    *,
    target_is_air_gapped: bool,
    airgap_enabled: bool,
) -> tuple[DelegationRequest, ...]:
    """Project only visible structured follow-up proposals into a handoff."""
    visible = visible_entries(
        entries,
        target_is_air_gapped=target_is_air_gapped,
        airgap_enabled=airgap_enabled,
    )
    requests: list[DelegationRequest] = []
    seen: set[str] = set()
    for entry in visible:
        for request in entry.delegation_requests:
            if request.request_id not in seen:
                seen.add(request.request_id)
                requests.append(request)
    return tuple(requests)


def build_cross_turn_handoff(
    ledger: Sequence[Mapping[str, Any]],
    *,
    target_is_air_gapped: bool,
    enabled: bool,
    airgap_enabled: bool,
) -> str:
    """Project the verified entity ledger for a later turn."""
    if not enabled or not ledger:
        return ""
    visible = visible_ledger(
        ledger,
        target_is_air_gapped=target_is_air_gapped,
        airgap_enabled=airgap_enabled,
    )
    return render_ledger(
        visible,
        target_is_air_gapped=False,
    )


def consolidate_ledger(
    existing: Sequence[Mapping[str, Any]],
    entries: Sequence[BlackboardEntry],
    artifacts: Mapping[str, Any] | None = None,
    *,
    enabled: bool,
) -> list[dict[str, Any]]:
    """Persist the bounded verified entity projection across turns."""
    if not enabled:
        return [dict(item) for item in existing if isinstance(item, Mapping)]
    return update_ledger(existing, entries, artifacts)


__all__ = [
    "build_cross_turn_handoff",
    "build_delegation_requests",
    "build_worker_handoff",
    "consolidate_ledger",
    "record_round",
]
