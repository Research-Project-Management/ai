"""Deterministic run-level token and USD budget governor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ai.harness.budget.tracker import RunCostTracker

BudgetStatus = Literal["ok", "warn", "exceeded"]


@dataclass(frozen=True)
class BudgetPolicy:
    """Configured token and USD spending ceilings for a single agent run."""

    max_tokens: int | None = None
    max_cost_usd: float | None = None
    warn_ratio: float = 0.8

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive when set.")
        if self.max_cost_usd is not None and self.max_cost_usd <= 0.0:
            raise ValueError("max_cost_usd must be positive when set.")
        if not 0.0 < self.warn_ratio <= 1.0:
            raise ValueError("warn_ratio must be in (0.0, 1.0].")


@dataclass(frozen=True)
class BudgetDecision:
    """Deterministic budget evaluation verdict for the active run."""

    status: BudgetStatus
    allow_continue: bool
    reason: str = ""
    remaining_tokens: int | None = None
    remaining_cost_usd: float | None = None


def evaluate_budget(tracker: RunCostTracker, policy: BudgetPolicy) -> BudgetDecision:
    """Evaluate accumulated `tracker` spend against `policy` limits."""
    used_tokens = tracker.total_tokens
    used_cost = tracker.total_cost_usd

    remaining_tokens = (
        max(0, policy.max_tokens - used_tokens) if policy.max_tokens is not None else None
    )
    remaining_cost = (
        max(0.0, policy.max_cost_usd - used_cost) if policy.max_cost_usd is not None else None
    )

    exceeded_reasons: list[str] = []
    if policy.max_tokens is not None and used_tokens >= policy.max_tokens:
        exceeded_reasons.append(f"token limit reached ({used_tokens}/{policy.max_tokens})")
    if policy.max_cost_usd is not None and used_cost >= policy.max_cost_usd:
        exceeded_reasons.append(
            f"USD budget reached (${used_cost:.4f}/${policy.max_cost_usd:.4f})"
        )
    if exceeded_reasons:
        return BudgetDecision(
            status="exceeded",
            allow_continue=False,
            reason="; ".join(exceeded_reasons),
            remaining_tokens=remaining_tokens,
            remaining_cost_usd=remaining_cost,
        )

    warn_reasons: list[str] = []
    if policy.max_tokens is not None and used_tokens >= policy.max_tokens * policy.warn_ratio:
        warn_reasons.append(f"token usage near ceiling ({used_tokens}/{policy.max_tokens})")
    if policy.max_cost_usd is not None and used_cost >= policy.max_cost_usd * policy.warn_ratio:
        warn_reasons.append(
            f"USD spend near ceiling (${used_cost:.4f}/${policy.max_cost_usd:.4f})"
        )
    if warn_reasons:
        return BudgetDecision(
            status="warn",
            allow_continue=True,
            reason="; ".join(warn_reasons),
            remaining_tokens=remaining_tokens,
            remaining_cost_usd=remaining_cost,
        )

    return BudgetDecision(
        status="ok",
        allow_continue=True,
        remaining_tokens=remaining_tokens,
        remaining_cost_usd=remaining_cost,
    )


__all__ = [
    "BudgetDecision",
    "BudgetPolicy",
    "BudgetStatus",
    "evaluate_budget",
]
