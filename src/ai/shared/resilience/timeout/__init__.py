"""Single timeout seam for request budgets and nested execution."""

from ai.shared.resilience.timeout.contracts import TimeoutBudget, TimeoutScope
from ai.shared.resilience.timeout.enforcement import enforce
from ai.shared.resilience.timeout.errors import DeadlineExceeded, TimeoutExceeded
from ai.shared.resilience.timeout.policy import child_budget, root_budget
from ai.shared.resilience.timeout.propagation import (
    attach_budget,
    budget_from_config,
    effective_timeout_seconds,
    remaining_seconds,
)

__all__ = [
    "DeadlineExceeded",
    "TimeoutBudget",
    "TimeoutExceeded",
    "TimeoutScope",
    "attach_budget",
    "budget_from_config",
    "child_budget",
    "effective_timeout_seconds",
    "enforce",
    "remaining_seconds",
    "root_budget",
]
