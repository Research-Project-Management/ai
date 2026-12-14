"""Execution governor: round-signature deduplication and reactive failure/escalation replanning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.harness.governance.policy import should_fallback_rag_to_web
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.routing.decision import RouteDecision

TargetSignature = tuple[str, str, tuple[str, ...], tuple[str, ...]]


def build_delegation_signature(
    targets: Sequence[AgentTaskAssignment],
) -> tuple[TargetSignature, ...]:
    """Build a normalized structural signature for one round's delegated targets."""
    return tuple(
        (t.agent, " ".join(t.instruction.lower().split()), t.source_ids, t.target_urls)
        for t in targets
    )


def format_round_signature(targets: Sequence[AgentTaskAssignment]) -> str:
    """Format human-readable round trace token (e.g. `rag_agent,web_search_agent`)."""
    return ",".join(f"{t.agent}[{t.task_id}]" if t.task_id else t.agent for t in targets)


def is_duplicate_delegation_round(
    decision: RouteDecision,
    previous_decision: RouteDecision | None,
    *,
    remaining_stages: Sequence[Any] = (),
    verification_feedback: str = "",
) -> bool:
    """Return True when `decision` repeats the exact prior delegation with no pending stages or feedback."""
    if (
        decision.mode != "delegate"
        or not decision.targets
        or previous_decision is None
        or previous_decision.mode != "delegate"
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


__all__ = [
    "TargetSignature",
    "build_delegation_signature",
    "format_round_signature",
    "is_duplicate_delegation_round",
    "should_reactively_replan",
]
