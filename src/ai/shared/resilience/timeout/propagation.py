"""RunnableConfig propagation for the canonical timeout budget."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.shared.resilience.timeout.contracts import TimeoutBudget, TimeoutScope
from ai.shared.resilience.timeout.policy import child_budget, root_budget

TIMEOUT_BUDGET_KEY = "timeout_budget"


def budget_from_config(config: RunnableConfig | None) -> TimeoutBudget | None:
    if not config:
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    raw = configurable.get(TIMEOUT_BUDGET_KEY)
    return raw if isinstance(raw, TimeoutBudget) else None


def attach_budget(
    config: RunnableConfig,
    seconds: float,
    *,
    scope: TimeoutScope = TimeoutScope.REQUEST,
) -> RunnableConfig:
    """Attach a root or narrower child budget without extending its parent."""
    parent = budget_from_config(config)
    budget = root_budget(seconds) if parent is None else child_budget(parent, seconds, scope)
    configurable: dict[str, Any] = dict(config.get("configurable") or {})
    configurable[TIMEOUT_BUDGET_KEY] = budget
    return {**config, "configurable": configurable}


def remaining_seconds(config: RunnableConfig | None) -> float | None:
    budget = budget_from_config(config)
    return None if budget is None else budget.remaining_seconds


def effective_timeout_seconds(
    config: RunnableConfig | None,
    configured_seconds: float | None,
) -> float | None:
    remaining = remaining_seconds(config)
    if remaining is None or configured_seconds is None:
        return remaining if configured_seconds is None else configured_seconds
    return min(configured_seconds, remaining)


__all__ = [
    "TIMEOUT_BUDGET_KEY",
    "attach_budget",
    "budget_from_config",
    "effective_timeout_seconds",
    "remaining_seconds",
]
