"""Execution enforcement for timeout budgets."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

from ai.shared.resilience.timeout.contracts import TimeoutBudget
from ai.shared.resilience.timeout.errors import DeadlineExceeded, TimeoutExceeded


async def enforce[T](
    operation: Awaitable[T],
    *,
    budget: TimeoutBudget | None,
    local_seconds: float | None = None,
) -> T:
    """Run one operation under the smaller of its local and request budgets."""
    remaining = budget.remaining_seconds if budget is not None else None
    timeout = local_seconds if remaining is None else (
        remaining if local_seconds is None else min(local_seconds, remaining)
    )
    if timeout is not None and timeout <= 0:
        raise DeadlineExceeded("timeout budget exhausted before operation started")
    try:
        if timeout is None:
            return await operation
        async with asyncio.timeout(timeout):
            return await operation
    except TimeoutError as exc:
        raise TimeoutExceeded("operation exceeded its timeout budget") from exc


__all__ = ["enforce"]
