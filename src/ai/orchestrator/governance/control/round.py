"""Round-level execution control for Governance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.orchestrator.governance.routing import should_fallback_rag_to_web
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.routing.decision import RouteDecision

TargetSignature = tuple[str, str, tuple[str, ...], tuple[str, ...]]


def build_delegation_signature(
    targets: Sequence[AgentTaskAssignment],
) -> tuple[TargetSignature, ...]:
    """Build a normalized structural signature for one delegation round."""
    return tuple(
        (t.agent, " ".join(t.instruction.lower().split()), t.source_ids, t.target_urls)
        for t in targets
    )


def format_round_signature(targets: Sequence[AgentTaskAssignment]) -> str:
    """Format the human-readable round trace token."""
    return ",".join(f"{t.agent}[{t.task_id}]" if t.task_id else t.agent for t in targets)


def is_duplicate_delegation_round(
    decision: RouteDecision,
    previous_decision: RouteDecision | None,
    *,
    remaining_stages: Sequence[Any] = (),
    verification_feedback: str = "",
) -> bool:
    """Return whether the exact delegation repeats without pending work."""
    if (
        decision.mode != "agent"
        or not decision.targets
        or previous_decision is None
        or previous_decision.mode != "agent"
        or not previous_decision.targets
        or bool(remaining_stages)
        or bool(verification_feedback.strip())
    ):
        return False
    return build_delegation_signature(decision.targets) == build_delegation_signature(
        previous_decision.targets
    )


def should_reactively_replan(
    *,
    prior_outputs: Sequence[AgentResult],
    executed_rounds: Sequence[str],
    request_context: Mapping[str, Any] | None,
    registry: AgentRegistry,
    airgap_enabled: bool = True,
    governor_enabled: bool = True,
) -> bool:
    """Detect whether a completed round warrants recovery or escalation."""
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
        out.status == "error" or bool(out.artifacts.get("all_tools_failed"))
        for out in latest_batch
    )
    # An explicit specialist request is already a caller-owned routing decision.
    # Replanning the same failed specialist only repeats the backend call and
    # obscures the actionable error (for example an expired delegation token).
    explicit_hint = str((request_context or {}).get("intent_hint") or "").strip().lower()
    if all_errored and explicit_hint in registry.names:
        return False
    return bool(all_errored and len(executed_rounds) == 1 and len(registry.names) > 1)


class RoundGovernance:
    """Adapter consumed by the runtime harness for round decisions."""

    is_duplicate_delegation_round = staticmethod(is_duplicate_delegation_round)
    should_reactively_replan = staticmethod(should_reactively_replan)


__all__ = [
    "TargetSignature",
    "build_delegation_signature",
    "format_round_signature",
    "is_duplicate_delegation_round",
    "should_reactively_replan",
    "RoundGovernance",
]
