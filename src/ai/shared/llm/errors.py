"""Provider failure classification shared by gateway retry and observability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class UpstreamFailure:
    """Small, stable interface for provider failure policy decisions."""

    kind: str
    retryable: bool
    rate_limited: bool = False
    status_code: int | None = None


def _exception_chain(exc: BaseException) -> tuple[BaseException, ...]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    for _ in range(8):
        if current is None or current in chain:
            break
        chain.append(current)
        current = current.__cause__ or current.__context__
    return tuple(chain)


def classify_upstream_failure(exc: BaseException) -> UpstreamFailure:
    """Classify transport and HTTP failures without exposing provider details to callers."""
    chain = _exception_chain(exc)
    status_codes = [
        getattr(item, "status_code", None)
        or getattr(getattr(item, "response", None), "status_code", None)
        for item in chain
    ]
    status_code = next((code for code in status_codes if isinstance(code, int)), None)
    names = " ".join(type(item).__name__.lower() for item in chain)

    if status_code == 429 or "ratelimit" in names or "rate_limit" in names:
        return UpstreamFailure("rate_limited", retryable=True, rate_limited=True, status_code=429)
    if status_code is not None and 500 <= status_code < 600:
        return UpstreamFailure("server_error", retryable=True, status_code=status_code)
    if status_code in {401, 403}:
        return UpstreamFailure("authentication", retryable=False, status_code=status_code)
    if status_code is not None and 400 <= status_code < 500:
        return UpstreamFailure("request_rejected", retryable=False, status_code=status_code)
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or "timeout" in names:
        return UpstreamFailure("timeout", retryable=True)
    network_types = (ConnectionError, OSError, httpx.NetworkError)
    if any(isinstance(item, network_types) for item in chain) or any(
        marker in names for marker in ("connection", "connecterror", "dns", "network")
    ):
        return UpstreamFailure("connection", retryable=True)
    return UpstreamFailure("unknown", retryable=False, status_code=status_code)


def failure_metadata(exc: BaseException) -> dict[str, Any]:
    """Return bounded, secret-free metadata suitable for logs and trace records."""
    failure = classify_upstream_failure(exc)
    return {
        "kind": failure.kind,
        "retryable": failure.retryable,
        "rate_limited": failure.rate_limited,
        "status_code": failure.status_code,
        "exception": type(exc).__name__,
    }


__all__ = ["UpstreamFailure", "classify_upstream_failure", "failure_metadata"]
