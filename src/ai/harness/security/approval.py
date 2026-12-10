"""Centralized deterministic HITL risk-approval gate built on shared HITL contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ai.shared.contracts.hitl import (
    is_blocked_by_policy,
    parse_hitl_approval,
    requires_confirmation,
    resolve_hitl_policy,
)

ApprovalStatus = Literal["allow", "confirm", "block"]


@dataclass(frozen=True)
class ApprovalVerdict:
    """Immutable decision produced by the centralized action-approval gate."""

    status: ApprovalStatus
    effective_policy: str
    risk_tier: str
    reason: str = ""

    @property
    def requires_human(self) -> bool:
        """Return True when execution must pause for explicit human approval."""
        return self.status == "confirm"

    @property
    def is_blocked(self) -> bool:
        """Return True when execution is unconditionally forbidden under the active policy."""
        return self.status == "block"


def evaluate_action_approval(
    *,
    risk_tier: str,
    default_policy: str = "destructive",
    autonomy_level: str | None = None,
    enabled: bool = True,
) -> ApprovalVerdict:
    """Evaluate whether a tool action of `risk_tier` may execute, requires HITL confirmation, or is blocked."""
    normalized_tier = (risk_tier or "").strip().lower() or "read"
    effective_policy = resolve_hitl_policy(default_policy, autonomy_level)
    if not enabled:
        return ApprovalVerdict(
            status="allow",
            effective_policy=effective_policy,
            risk_tier=normalized_tier,
            reason="approval gate disabled",
        )
    if is_blocked_by_policy(normalized_tier, effective_policy):
        return ApprovalVerdict(
            status="block",
            effective_policy=effective_policy,
            risk_tier=normalized_tier,
            reason=f"risk tier '{normalized_tier}' blocked by '{effective_policy}' policy",
        )
    if requires_confirmation(normalized_tier, effective_policy):
        return ApprovalVerdict(
            status="confirm",
            effective_policy=effective_policy,
            risk_tier=normalized_tier,
            reason=f"risk tier '{normalized_tier}' requires approval under '{effective_policy}' policy",
        )
    return ApprovalVerdict(
        status="allow",
        effective_policy=effective_policy,
        risk_tier=normalized_tier,
    )


def verify_approval_response(decision: Any, *, interrupt_id: str | None = None) -> bool:
    """Parse human resume payloads into a strict boolean approval decision."""
    return parse_hitl_approval(decision, interrupt_id=interrupt_id)


__all__ = [
    "ApprovalStatus",
    "ApprovalVerdict",
    "evaluate_action_approval",
    "verify_approval_response",
]
