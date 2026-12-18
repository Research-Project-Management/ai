"""Pure error contracts, secret redaction, and client-safe error sanitization."""

from __future__ import annotations

import re
from typing import Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)

_URL_RE: Final[re.Pattern[str]] = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"')>\]]+")
_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?:/[\w.-]+){2,}|[A-Za-z]:\\[^\s\"']+")
SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_UNSAFE_BRACKET_RE: Final[re.Pattern[str]] = re.compile(r"[{<]+")

CONTEXT_OVERFLOW_MARKERS: Final[tuple[str, ...]] = (
    "context_length_exceeded",
    "maximum context length",
    "too many tokens",
    "context window",
    "prompt is too long",
    "exceeds the context",
    "input is too long",
)

ErrorCode = Literal[
    "empty_query",
    "timeout",
    "cancelled",
    "max_steps",
    "upstream_failure",
    "backend_failure",
    "tool_failure",
    "validation_failure",
    "internal_failure",
]
ErrorSeverity = Literal["warning", "error", "critical"]
ErrorRemediation = Literal["retry", "replan", "clarify", "inspect", "abort"]

_TIMEOUT_MRO_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("httpx", "TimeoutException"),
        ("openai", "APITimeoutError"),
    }
)
_CONNECTION_MRO_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("httpx", "NetworkError"),
        ("httpx", "ConnectError"),
        ("openai", "APIConnectionError"),
    }
)


class BackendGatewayError(RuntimeError):
    """Base structured error raised when a Flux Backend gateway call fails."""

    def __init__(self, status_code: int | None, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class AgentError(BaseModel):
    """Structured, client-safe failure metadata returned with an agent result."""

    model_config = ConfigDict(frozen=True)

    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    code: ErrorCode
    source: Literal["upstream_llm", "backend_api", "tool", "internal"]
    severity: ErrorSeverity = "error"
    retryable: bool = False
    message: str = Field(..., min_length=1, max_length=500)
    stage: str = Field(default="agent", min_length=1, max_length=80)
    remediation: ErrorRemediation = "inspect"
    details: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_failure(
        cls,
        message: str,
        *,
        source: Literal["upstream_llm", "backend_api", "tool", "internal"] = "internal",
        stop_reason: str = "error",
    ) -> AgentError:
        normalized_message = message.strip().lower()
        code = cast(
            ErrorCode,
            {
                "timed_out": "timeout",
                "cancelled": "cancelled",
                "max_steps": "max_steps",
                "empty_query": "empty_query",
            }.get(
                stop_reason,
                {
                    "upstream_llm": "upstream_failure",
                    "backend_api": "backend_failure",
                    "tool": "tool_failure",
                }.get(source, "internal_failure"),
            ),
        )
        if "empty query" in normalized_message:
            code = "empty_query"
        retryable = code in {"timeout", "upstream_failure", "backend_failure", "tool_failure"}
        remediation: ErrorRemediation = "retry" if retryable else "inspect"
        return cls(
            code=code,
            source=source,
            retryable=retryable,
            message=sanitize_error_message(message),
            remediation=remediation,
        )


def _matches_mro(exc: BaseException, pairs: frozenset[tuple[str, str]]) -> bool:
    return any(
        (cls.__module__.split(".", 1)[0], cls.__name__) in pairs for cls in type(exc).__mro__
    )


def sanitize_error_message(exc: Exception | str, *, max_len: int = 150) -> str:
    """Return a client-safe error summary stripped of internal URLs, paths, secrets, and tracebacks."""
    if isinstance(exc, BaseException):
        if isinstance(exc, TimeoutError) or _matches_mro(exc, _TIMEOUT_MRO_PAIRS):
            return "The AI request timed out. Please try again."
        if isinstance(exc, (ConnectionError, OSError)) or _matches_mro(exc, _CONNECTION_MRO_PAIRS):
            return "Temporary upstream service error. Please try again."

    raw = (exc if isinstance(exc, str) else str(exc or "")).strip()
    if not raw or "traceback (most recent call last)" in raw.lower():
        return "An unexpected error occurred while processing the request."

    first_line = raw.splitlines()[0].strip()
    redacted = _URL_RE.sub("[redacted-url]", first_line)
    redacted = SECRET_RE.sub("[redacted]", redacted)
    redacted = _PATH_RE.sub("[redacted-path]", redacted)
    redacted = _UNSAFE_BRACKET_RE.sub("", redacted).strip()
    if not redacted or redacted in {"[redacted-url]", "[redacted]", "[redacted-path]"}:
        return "An unexpected error occurred while processing the request."
    return redacted[:max_len]


__all__ = [
    "CONTEXT_OVERFLOW_MARKERS",
    "SECRET_RE",
    "AgentError",
    "BackendGatewayError",
    "ErrorCode",
    "ErrorRemediation",
    "ErrorSeverity",
    "sanitize_error_message",
]
