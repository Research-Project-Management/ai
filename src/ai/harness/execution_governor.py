"""Reactive round failure-recovery and clarification escalation governor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.harness.scope_airgap import should_fallback_rag_to_web
from ai.shared.contracts.agent_spec import AgentOutput
from ai.shared.contracts.orchestration import AgentRegistry


def should_reactively_replan(
    *,
    prior_outputs: Sequence[AgentOutput],
    executed_rounds: Sequence[str],
    request_context: Mapping[str, Any] | None,
    registry: AgentRegistry,
    airgap_enabled: bool = True,
    governor_enabled: bool = True,
) -> bool:
    """Detect whether the completed round warrants returning to `supervisor` for recovery/escalation."""
    if not prior_outputs:
        return False
    if airgap_enabled and should_fallback_rag_to_web(prior_outputs, request_context, registry):
        return True
    if not governor_enabled:
        return False

    last_round_spec = executed_rounds[-1] if executed_rounds else ""
    last_count = max(1, len([part for part in last_round_spec.split(",") if part.strip()]))
    latest_batch = prior_outputs[-last_count:]

    has_unresolved = any(bool(out.artifacts.get("unresolved_questions")) for out in latest_batch)
    if has_unresolved and len(executed_rounds) == 1:
        return True

    all_errored = all(
        out.status == "error" or bool(out.artifacts.get("all_tools_failed")) for out in latest_batch
    )
    return bool(all_errored and len(executed_rounds) == 1 and len(registry.names) > 1)


__all__ = ["should_reactively_replan"]
