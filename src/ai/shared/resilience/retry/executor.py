"""Bounded retry executor with one timeout-budget ownership model."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from ai.shared.resilience.retry.contracts import RetryConfig
from ai.shared.resilience.timeout.contracts import TimeoutBudget
from ai.shared.resilience.timeout.enforcement import enforce
from ai.shared.resilience.timeout.errors import DeadlineExceeded


async def execute_with_retry[T](
    operation: Callable[[int], Awaitable[T]],
    *,
    retry: RetryConfig,
    should_retry: Callable[[Exception], bool],
    budget: TimeoutBudget | None = None,
    attempt_timeout_seconds: float | None = None,
) -> T:
    """Run a transient operation with bounded attempts and deadline-aware backoff.

    ``should_retry`` is the Strategy supplied by the caller. This module owns only
    mechanics: attempt numbering, timeout enforcement, backoff, and budget checks.
    """
    last_error: Exception | None = None
    for attempt in range(1, retry.max_attempts + 1):
        try:
            return await enforce(
                operation(attempt),
                budget=budget,
                local_seconds=attempt_timeout_seconds,
            )
        except Exception as exc:
            if isinstance(exc, DeadlineExceeded):
                if last_error is not None:
                    raise last_error from exc
                raise
            last_error = exc
            if attempt >= retry.max_attempts or not should_retry(exc):
                raise
            delay = retry.delay_seconds(attempt=attempt)
            if budget is not None and budget.remaining_seconds <= delay:
                raise
            if delay:
                await asyncio.sleep(delay)
    raise RuntimeError("retry executor exhausted without an operation result")


__all__ = ["execute_with_retry"]
