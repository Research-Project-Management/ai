"""Model-visible audit record contracts and per-run ContextVar binding."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.context import safe_reset_contextvar


class AuditMessage(BaseModel):
    """Compact snapshot of one message sent to an LLM."""

    model_config = ConfigDict(frozen=True)

    role: str
    content: str


class ModelCallRecord(BaseModel):
    """Immutable audit entry capturing what a model saw and returned in one call."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(..., min_length=1)
    space_id: str = Field(..., min_length=1)
    model: str = ""
    role: str = ""
    messages: tuple[AuditMessage, ...] = ()
    output_preview: str = ""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    ok: bool = True
    error: str | None = None
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


@runtime_checkable
class RunAuditStore(Protocol):
    """Tenant-isolated store for per-trace model-visible audit records."""

    async def record(self, entry: ModelCallRecord) -> None:
        """Append one `ModelCallRecord` under `(entry.space_id, entry.trace_id)`."""
        ...

    async def list_by_trace(self, space_id: str, trace_id: str) -> list[ModelCallRecord]:
        """Return recorded model calls for `(space_id, trace_id)` in execution order."""
        ...


_AUDIT_CTX: ContextVar[tuple[RunAuditStore, str, str] | None] = ContextVar(
    "flux_run_audit_ctx",
    default=None,
)


@contextmanager
def bind_run_audit(
    store: RunAuditStore | None,
    *,
    space_id: str = "",
    trace_id: str = "",
) -> Iterator[None]:
    """Bind a `RunAuditStore` and `(space_id, trace_id)` scope for the current async run."""
    if store is None or not space_id.strip() or not trace_id.strip():
        yield
        return
    token = _AUDIT_CTX.set((store, space_id.strip(), trace_id.strip()))
    try:
        yield
    finally:
        safe_reset_contextvar(_AUDIT_CTX, token)


def _clip(text: str, limit: int = 3_000) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = max(0, limit - head - 32)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}"


def _extract_audit_messages(raw_input: Any) -> tuple[AuditMessage, ...]:
    if isinstance(raw_input, str):
        return (AuditMessage(role="user", content=_clip(raw_input)),)
    if not isinstance(raw_input, list | tuple):
        return ()
    items: list[AuditMessage] = []
    for msg in raw_input:
        if isinstance(msg, dict):
            role = str(msg.get("role") or "unknown")
            content = str(msg.get("content") or "")
        else:
            role = str(getattr(msg, "type", "") or type(msg).__name__)
            raw_content = getattr(msg, "content", "")
            content = raw_content if isinstance(raw_content, str) else str(raw_content)
        items.append(AuditMessage(role=role, content=_clip(content)))
    return tuple(items)


async def record_current_model_call(
    *,
    raw_input: Any,
    model: str,
    role: str,
    output_text: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    ok: bool,
    error: str | None = None,
) -> None:
    """Record a model call to the active run's `RunAuditStore` when bound (fail-soft)."""
    bound = _AUDIT_CTX.get()
    if bound is None:
        return
    store, space_id, trace_id = bound
    entry = ModelCallRecord(
        trace_id=trace_id,
        space_id=space_id,
        model=model,
        role=role,
        messages=_extract_audit_messages(raw_input),
        output_preview=_clip(output_text, limit=1_500),
        input_tokens=max(0, input_tokens),
        output_tokens=max(0, output_tokens),
        latency_ms=max(0.0, round(latency_ms, 2)),
        ok=ok,
        error=error[:240] if error else None,
    )
    try:
        await store.record(entry)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Audit store record failed (fail-soft): %s", type(exc).__name__
        )
