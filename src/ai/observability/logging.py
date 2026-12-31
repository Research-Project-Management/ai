"""Structured JSON logging with automatic `trace_id` and `space_id` ContextVar correlation."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from ai.shared.config.server import ServerConfig
from ai.shared.contracts.identity.space import safe_reset_contextvar

_TRACE_ID_CTX: ContextVar[str] = ContextVar("ai_log_trace_id", default="")
_SPACE_ID_CTX: ContextVar[str] = ContextVar("ai_log_space_id", default="")


@contextmanager
def bind_log_context(*, trace_id: str = "", space_id: str = "") -> Iterator[None]:
    """Bind `trace_id` and `space_id` onto the current async context for structured logs."""
    t_tok = _TRACE_ID_CTX.set(trace_id.strip())
    s_tok = _SPACE_ID_CTX.set(space_id.strip())
    try:
        yield
    finally:
        safe_reset_contextvar(_TRACE_ID_CTX, t_tok)
        safe_reset_contextvar(_SPACE_ID_CTX, s_tok)


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON formatter attaching UTC timestamp, PID, `trace_id`, and `space_id`."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "pid": record.process,
        }
        trace_id = _TRACE_ID_CTX.get()
        if trace_id:
            payload["trace_id"] = trace_id
        space_id = _SPACE_ID_CTX.get()
        if space_id:
            payload["space_id"] = space_id
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(
    *,
    app_env: str = "development",
    log_format: str | None = None,
    level: int = logging.INFO,
) -> None:
    """Configure root logging as JSON in production (or `LOG_FORMAT=json`), else plain text."""
    raw_fmt = log_format if log_format is not None else ServerConfig().log_format
    resolved = raw_fmt.strip().lower()
    use_json = resolved == "json" or (not resolved and app_env.strip().lower() == "production")

    root = logging.getLogger()
    root.setLevel(level)
    handler = logging.StreamHandler()
    if use_json:
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.handlers.clear()
    root.addHandler(handler)
