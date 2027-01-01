"""Resilient execution helper (Timeout, Bounded Retry, Circuit Breaker, TTL Cache, Metrics)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

import httpx

from ai.observability.metrics import ToolExecutionMetrics
from ai.shared.contracts.errors import BackendGatewayError
from ai.shared.contracts.identity.space import safe_reset_contextvar
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.resilience.contracts import ToolCache
from ai.shared.resilience.retry.contracts import RetryConfig
from ai.shared.resilience.retry.executor import execute_with_retry
from ai.shared.resilience.timeout.contracts import TimeoutBudget, TimeoutScope
from ai.shared.resilience.timeout.errors import DeadlineExceeded
from ai.shared.resilience.timeout.policy import root_budget

_ACTIVE_METRICS: ContextVar[ToolExecutionMetrics | None] = ContextVar(
    "flux_tool_metrics", default=None
)


@contextmanager
def bind_tool_metrics(metrics: ToolExecutionMetrics | None) -> Iterator[None]:
    """Record every tool call made inside this context into `metrics`."""
    token = _ACTIVE_METRICS.set(metrics)
    try:
        yield
    finally:
        safe_reset_contextvar(_ACTIVE_METRICS, token)


def _record(name: str, started: float, *, ok: bool, cache_hit: bool = False) -> None:
    metrics = _ACTIVE_METRICS.get()
    if metrics is not None:
        metrics.record_call(
            name,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            ok=ok,
            cache_hit=cache_hit,
        )


def _is_retryable_tool_failure(exc: Exception) -> bool:
    """Retry only transient transport/status failures, never validation or auth errors."""
    if isinstance(exc, DeadlineExceeded):
        return False
    if isinstance(exc, (TimeoutError, OSError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if isinstance(exc, BackendGatewayError) and status_code is None:
        return True
    return isinstance(status_code, int) and (
        status_code in {408, 429} or 500 <= status_code < 600
    )


async def execute_tool_safely[T](
    fn: Callable[..., Awaitable[T]],
    *args: Any,
    timeout_seconds: float = 15.0,
    total_timeout_seconds: float | None = None,
    max_retries: int = 1,
    retry_base_delay_seconds: float = 0.25,
    retry_max_delay_seconds: float = 2.0,
    circuit_breaker: CircuitBreaker | None = None,
    cache: ToolCache | None = None,
    cache_key: str | None = None,
    cache_ttl_seconds: int = 300,
    tool_name: str | None = None,
    budget: TimeoutBudget | None = None,
    **kwargs: Any,
) -> T:
    """Invoke an async tool guarded by optional TTL cache, Circuit Breaker, timeout & retries."""
    name = tool_name or getattr(fn, "__name__", "tool")
    started = time.perf_counter()
    if cache is not None and cache_key:
        cached = await cache.get(cache_key)
        if cached is not None:
            _record(name, started, ok=True, cache_hit=True)
            return cast(T, cached)

    if circuit_breaker is not None:
        await circuit_breaker.allow_request()

    try:
        operation_budget = budget
        if total_timeout_seconds is not None:
            if total_timeout_seconds <= 0:
                raise TimeoutError(f"Tool '{name}' exceeded its total timeout")
            operation_budget = (
                budget.child(total_timeout_seconds, TimeoutScope.TOOL)
                if budget is not None
                else root_budget(total_timeout_seconds)
            )
        result = await execute_with_retry(
            lambda _attempt: fn(*args, **kwargs),
            retry=RetryConfig(
                max_attempts=max(0, max_retries) + 1,
                base_delay_seconds=retry_base_delay_seconds,
                max_delay_seconds=retry_max_delay_seconds,
            ),
            should_retry=_is_retryable_tool_failure,
            budget=operation_budget,
            attempt_timeout_seconds=timeout_seconds,
        )
        if circuit_breaker is not None:
            await circuit_breaker.record_success()
        if cache is not None and cache_key:
            await cache.set(cache_key, result, ttl_seconds=cache_ttl_seconds)
        _record(name, started, ok=True)
        return result
    except asyncio.CancelledError:
        if circuit_breaker is not None:
            await circuit_breaker.release_probe()
        raise
    except Exception:
        if circuit_breaker is not None:
            await circuit_breaker.record_failure()
        _record(name, started, ok=False)
        raise
