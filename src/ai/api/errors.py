"""Shared client-safe error sanitization and upstream provider error translation."""

from __future__ import annotations

import math
import re
from typing import Final

import httpx
import openai
from fastapi import HTTPException, status

from ai.shared.resilience.contracts import CircuitOpenError

_URL_RE: Final[re.Pattern[str]] = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"')>\]]+")
_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?:/[\w.-]+){2,}|[A-Za-z]:\\[^\s\"']+")
_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_DEFAULT_RETRY_AFTER: Final[str] = "5"


def sanitize_error_message(exc: Exception) -> str:
    """Return a client-safe error summary stripped of internal URLs, paths, secrets, and tracebacks."""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException, openai.APITimeoutError)):
        return "The AI request timed out. Please try again."
    if isinstance(exc, (ConnectionError, OSError, openai.APIConnectionError)):
        return "Temporary upstream service error. Please try again."

    raw = str(exc or "").strip()
    if not raw or "traceback (most recent call last)" in raw.lower():
        return "An unexpected error occurred while processing the request."

    first_line = raw.splitlines()[0].strip()
    redacted = _URL_RE.sub("[redacted-url]", first_line)
    redacted = _SECRET_RE.sub("[redacted]", redacted)
    redacted = _PATH_RE.sub("[redacted-path]", redacted)
    if not redacted or redacted in {"[redacted-url]", "[redacted]", "[redacted-path]"}:
        return "An unexpected error occurred while processing the request."
    return redacted[:200]


def _build_http_error(
    *,
    status_code: int,
    code: str,
    message: str,
    trace_id: str,
    retry_after: str | None = None,
) -> HTTPException:
    headers = {"Retry-After": retry_after} if retry_after is not None else None
    return HTTPException(
        status_code=status_code,
        detail={"error": code, "message": message, "trace_id": trace_id},
        headers=headers,
    )


def translate_upstream_error(
    exc: Exception,
    *,
    trace_id: str,
    is_byok: bool = False,
) -> HTTPException | None:
    """Translate known upstream LLM / network / circuit-breaker failures into HTTPException.

    Returns `None` for non-upstream exceptions so genuine application bugs still surface as 500.
    """
    if isinstance(exc, openai.RateLimitError):
        return _build_http_error(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="upstream_rate_limited",
            message="AI provider is temporarily rate-limited. Please retry shortly.",
            trace_id=trace_id,
            retry_after=_DEFAULT_RETRY_AFTER,
        )

    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException, TimeoutError)):
        return _build_http_error(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            code="upstream_timeout",
            message="The AI provider timed out. Please try again.",
            trace_id=trace_id,
            retry_after=_DEFAULT_RETRY_AFTER,
        )

    if isinstance(exc, CircuitOpenError):
        retry_after = str(max(1, math.ceil(exc.retry_after_seconds)))
        return _build_http_error(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="upstream_unavailable",
            message="AI provider is temporarily unavailable. Please try again.",
            trace_id=trace_id,
            retry_after=retry_after,
        )

    if isinstance(exc, openai.AuthenticationError):
        return _build_http_error(
            status_code=status.HTTP_401_UNAUTHORIZED if is_byok else status.HTTP_502_BAD_GATEWAY,
            code="upstream_auth_error",
            message="AI provider authentication failed. Check provider credentials.",
            trace_id=trace_id,
        )

    if isinstance(exc, openai.PermissionDeniedError):
        return _build_http_error(
            status_code=status.HTTP_403_FORBIDDEN if is_byok else status.HTTP_502_BAD_GATEWAY,
            code="upstream_auth_error",
            message="AI provider rejected the request permissions.",
            trace_id=trace_id,
        )

    if isinstance(exc, openai.BadRequestError):
        return _build_http_error(
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="upstream_bad_request",
            message=sanitize_error_message(exc),
            trace_id=trace_id,
        )

    if isinstance(exc, openai.APIStatusError):
        code_num = getattr(exc, "status_code", None)
        if code_num == status.HTTP_429_TOO_MANY_REQUESTS:
            return _build_http_error(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                code="upstream_rate_limited",
                message="AI provider is temporarily rate-limited. Please retry shortly.",
                trace_id=trace_id,
                retry_after=_DEFAULT_RETRY_AFTER,
            )
        if code_num == status.HTTP_503_SERVICE_UNAVAILABLE:
            return _build_http_error(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                code="upstream_unavailable",
                message="AI provider is temporarily unavailable. Please try again.",
                trace_id=trace_id,
                retry_after=_DEFAULT_RETRY_AFTER,
            )
        if code_num == status.HTTP_504_GATEWAY_TIMEOUT:
            return _build_http_error(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                code="upstream_timeout",
                message="The AI provider timed out. Please try again.",
                trace_id=trace_id,
                retry_after=_DEFAULT_RETRY_AFTER,
            )
        return _build_http_error(
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="upstream_error",
            message="Upstream AI service error. Please try again.",
            trace_id=trace_id,
        )

    if isinstance(exc, (openai.APIConnectionError, httpx.HTTPError, ConnectionError)):
        return _build_http_error(
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="upstream_error",
            message="Upstream AI service error. Please try again.",
            trace_id=trace_id,
        )

    return None
