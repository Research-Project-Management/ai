"""Creation and derivation rules for timeout budgets."""

from __future__ import annotations

import time

from ai.shared.resilience.timeout.contracts import TimeoutBudget, TimeoutScope


def root_budget(seconds: float) -> TimeoutBudget:
    if seconds <= 0:
        raise ValueError("request timeout must be positive")
    return TimeoutBudget(time.monotonic() + seconds, TimeoutScope.REQUEST)


def child_budget(parent: TimeoutBudget, seconds: float, scope: TimeoutScope) -> TimeoutBudget:
    """Derive a child budget; a child can never extend its parent."""
    return parent.child(seconds, scope)


__all__ = ["child_budget", "root_budget"]
