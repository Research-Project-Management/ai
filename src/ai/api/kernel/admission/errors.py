"""Shared client-safe error sanitization and upstream provider error translation."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

import httpx
import openai
from fastapi import HTTPException, status

from ai.shared.contracts.errors import CONTEXT_OVERFLOW_MARKERS, sanitize_error_message
from ai.shared.contracts.output import ResponseEnvelope, ResponseError, ResponseMeta
from ai.shared.resilience.contracts import CircuitOpenError

logger = logging.getLogger(__name__)

_DEFAULT_RETRY_AFTER: Final[str] = "5"
_QUOTA_MARKERS: Final[tuple[str, ...]] = (
    "insufficient_quota",
    "credit_balance",
    "exceeded your current quota",
    "insufficient credits",
    "out of credits",
    "billing",
    "spend limit",
    "spending limit",
)
_CONTEXT_LIMIT_MARKERS: Final[tuple[str, ...]] = CONTEXT_OVERFLOW_MARKERS


@dataclass(frozen=True, slots=True)
class ClassifiedUpstreamError:
    """Structured upstream LLM/provider error shared by HTTP and SSE error paths."""

    status_code: int
    code: str
    message: str
    trace_id: str
    is_byok: bool = False
    retryable: bool = False
    retry_after: str | None = None

    def to_response_envelope(self) -> ResponseEnvelope:
        """Build the canonical v2 error envelope without exposing provider details."""
        action = "retry" if self.retryable else "none"
        if self.code in {"upstream_authentication_error", "upstream_permission_error"}:
            action = "reauthenticate"
        return ResponseEnvelope(
            status="error",
            error=ResponseError(
                code=self.code,
                message=self.message,
                retryable=self.retryable,
                action=action,
            ),
            meta=ResponseMeta(trace_id=self.trace_id),
        )

    def to_http_exception(self) -> HTTPException:
        headers = {"Retry-After": self.retry_after} if self.retry_after is not None else None
        response = self.to_response_envelope().model_dump(mode="json")
        return HTTPException(
            status_code=self.status_code,
            detail={
                "error": self.code,
                "message": self.message,
                "trace_id": self.trace_id,
                "is_byok": self.is_byok,
                "retryable": self.retryable,
                "response": response,
            },
            headers=headers,
        )

    def to_sse_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "trace_id": self.trace_id,
            "code": self.code,
            "status": self.status_code,
            "message": self.message,
            "is_byok": self.is_byok,
            "retryable": self.retryable,
        }
        if self.retry_after is not None:
            payload["retry_after"] = self.retry_after
        return payload


def _extract_retry_after(exc: Exception) -> str | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _lower_error_text(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    return f"{exc} {body or ''}".lower()


_STATUS_ERROR_MAP: Final[dict[int, tuple[str, str, str | None]]] = {
    status.HTTP_429_TOO_MANY_REQUESTS: (
        "upstream_rate_limited",
        "AI provider is temporarily rate-limited. Please retry shortly.",
        _DEFAULT_RETRY_AFTER,
    ),
    status.HTTP_503_SERVICE_UNAVAILABLE: (
        "upstream_unavailable",
        "AI provider is temporarily unavailable. Please try again.",
        _DEFAULT_RETRY_AFTER,
    ),
    status.HTTP_504_GATEWAY_TIMEOUT: (
        "upstream_timeout",
        "The AI provider timed out. Please try again.",
        _DEFAULT_RETRY_AFTER,
    ),
}


def classify_upstream_error(
    exc: Exception,
    *,
    trace_id: str,
    is_byok: bool = False,
) -> ClassifiedUpstreamError | None:
    """Classify known upstream LLM / network / circuit-breaker failures into structured errors.

    Returns `None` for non-upstream exceptions so genuine application bugs still surface as 500.
    """
    lower_text = _lower_error_text(exc)

    if isinstance(exc, openai.RateLimitError):
        if any(marker in lower_text for marker in _QUOTA_MARKERS):
            return ClassifiedUpstreamError(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                code="byok_insufficient_quota" if is_byok else "upstream_quota_exceeded",
                message=(
                    "Your personal API account has run out of credits or reached its spending limit."
                    if is_byok
                    else "AI provider quota exceeded. Please try again later."
                ),
                trace_id=trace_id,
                is_byok=is_byok,
                retryable=False,
            )
        return ClassifiedUpstreamError(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="upstream_rate_limited",
            message="AI provider is temporarily rate-limited. Please retry shortly.",
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=True,
            retry_after=_extract_retry_after(exc) or _DEFAULT_RETRY_AFTER,
        )

    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException, TimeoutError)):
        return ClassifiedUpstreamError(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            code="upstream_timeout",
            message="The AI provider timed out. Please try again.",
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=True,
            retry_after=_DEFAULT_RETRY_AFTER,
        )

    if isinstance(exc, CircuitOpenError):
        retry_after = str(max(1, math.ceil(exc.retry_after_seconds)))
        return ClassifiedUpstreamError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="upstream_unavailable",
            message="AI provider is temporarily unavailable. Please try again.",
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=True,
            retry_after=retry_after,
        )

    if isinstance(exc, openai.AuthenticationError):
        return ClassifiedUpstreamError(
            status_code=status.HTTP_401_UNAUTHORIZED if is_byok else status.HTTP_502_BAD_GATEWAY,
            code="byok_invalid_key" if is_byok else "upstream_auth_error",
            message=(
                "Your personal API key was rejected or expired. Update it in Settings or switch to Flux default."
                if is_byok
                else "AI provider authentication failed. Check provider credentials."
            ),
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=False,
        )

    if isinstance(exc, openai.PermissionDeniedError):
        return ClassifiedUpstreamError(
            status_code=status.HTTP_403_FORBIDDEN if is_byok else status.HTTP_502_BAD_GATEWAY,
            code="byok_permission_denied" if is_byok else "upstream_auth_error",
            message=(
                "Your personal API key does not have permission for this model or endpoint."
                if is_byok
                else "AI provider rejected the request permissions."
            ),
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=False,
        )

    if isinstance(exc, openai.NotFoundError):
        return ClassifiedUpstreamError(
            status_code=status.HTTP_404_NOT_FOUND if is_byok else status.HTTP_502_BAD_GATEWAY,
            code="byok_invalid_model" if is_byok else "upstream_error",
            message=(
                "The configured personal model or endpoint was not found. Check your model ID in Settings."
                if is_byok
                else "Upstream AI model endpoint was not found."
            ),
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=False,
        )

    if isinstance(exc, openai.BadRequestError):
        if any(marker in lower_text for marker in _CONTEXT_LIMIT_MARKERS):
            return ClassifiedUpstreamError(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                code="context_length_exceeded",
                message="This conversation exceeds the model's context limit. Start a new chat or detach large files.",
                trace_id=trace_id,
                is_byok=is_byok,
                retryable=False,
            )
        detail_msg = sanitize_error_message(exc)
        return ClassifiedUpstreamError(
            status_code=status.HTTP_400_BAD_REQUEST if is_byok else status.HTTP_502_BAD_GATEWAY,
            code="byok_bad_request" if is_byok else "upstream_bad_request",
            message=(
                f"Personal API configuration rejected the request ({detail_msg}). Check your model or endpoint in Settings."
                if is_byok
                else detail_msg
            ),
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=False,
        )

    if isinstance(exc, openai.APIStatusError):
        code_num = getattr(exc, "status_code", None)
        if code_num == status.HTTP_402_PAYMENT_REQUIRED or any(
            marker in lower_text for marker in _QUOTA_MARKERS
        ):
            return ClassifiedUpstreamError(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                code="byok_insufficient_quota" if is_byok else "upstream_quota_exceeded",
                message=(
                    "Your personal API account has run out of credits or reached its spending limit."
                    if is_byok
                    else "AI provider quota exceeded. Please try again later."
                ),
                trace_id=trace_id,
                is_byok=is_byok,
                retryable=False,
            )
        if code_num == 529 or (isinstance(code_num, int) and code_num in _STATUS_ERROR_MAP):
            mapped = status.HTTP_503_SERVICE_UNAVAILABLE if code_num == 529 else int(code_num)
            err_code, err_msg, default_retry = _STATUS_ERROR_MAP[mapped]
            return ClassifiedUpstreamError(
                status_code=mapped,
                code=err_code,
                message=err_msg,
                trace_id=trace_id,
                is_byok=is_byok,
                retryable=True,
                retry_after=_extract_retry_after(exc) or default_retry,
            )
        return ClassifiedUpstreamError(
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="byok_upstream_error" if is_byok else "upstream_error",
            message="Upstream AI service error. Please try again.",
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=True,
        )

    if isinstance(exc, (openai.APIConnectionError, httpx.HTTPError, ConnectionError)):
        return ClassifiedUpstreamError(
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="byok_connection_error" if is_byok else "upstream_connection_error",
            message=(
                "Could not connect to your personal API endpoint. Check the Base URL in Settings."
                if is_byok
                else "Upstream AI service error. Please try again."
            ),
            trace_id=trace_id,
            is_byok=is_byok,
            retryable=True,
        )

    return None


def translate_upstream_error(
    exc: Exception,
    *,
    trace_id: str,
    is_byok: bool = False,
) -> HTTPException | None:
    """Translate known upstream LLM / network / circuit-breaker failures into HTTPException."""
    classified = classify_upstream_error(exc, trace_id=trace_id, is_byok=is_byok)
    return classified.to_http_exception() if classified is not None else None


@contextmanager
def translate_upstream_errors(
    *,
    trace_id: str,
    is_byok: bool = False,
    log_context: str | None = None,
) -> Iterator[None]:
    """Context manager translating known upstream LLM/network errors into HTTPException."""
    try:
        yield
    except Exception as exc:
        http_exc = translate_upstream_error(exc, trace_id=trace_id, is_byok=is_byok)
        if http_exc is not None:
            if log_context:
                logger.warning(
                    "Upstream AI error in %s (trace_id=%s, status=%s): %s",
                    log_context,
                    trace_id,
                    http_exc.status_code,
                    exc,
                )
            raise http_exc from exc
        raise
