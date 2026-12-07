"""Pure error contracts, secret redaction, and client-safe error sanitization."""

from __future__ import annotations

import re
from typing import Final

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
    "BackendGatewayError",
    "CONTEXT_OVERFLOW_MARKERS",
    "SECRET_RE",
    "sanitize_error_message",
]
