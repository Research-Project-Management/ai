"""Per-run `ContextVar` audit binding and fail-soft model-call recorder."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ai.shared.contracts.audit import AuditMessage, ModelCallRecord, RunAuditStore
from ai.shared.contracts.space_identity import safe_reset_contextvar

logger = logging.getLogger(__name__)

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


def _extract_prompt_metadata(raw_input: Any) -> tuple[str | None, str | None, str | None]:
    if not isinstance(raw_input, list | tuple):
        return None, None, None
    for msg in raw_input:
        raw = getattr(msg, "additional_kwargs", None)
        if not isinstance(raw, dict):
            continue
        prompt_id = raw.get("prompt_id")
        prompt_version = raw.get("prompt_version") or raw.get("version")
        prompt_hash = raw.get("prompt_hash")
        if prompt_id or prompt_version or prompt_hash:
            return (
                str(prompt_id) if prompt_id else None,
                str(prompt_version) if prompt_version else None,
                str(prompt_hash) if prompt_hash else None,
            )
    return None, None, None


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
    prompt_id, prompt_version, prompt_hash = _extract_prompt_metadata(raw_input)
    entry = ModelCallRecord(
        trace_id=trace_id,
        space_id=space_id,
        model=model,
        role=role,
        prompt_id=prompt_id,
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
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
        logger.warning("Audit store record failed (fail-soft): %s", type(exc).__name__)


__all__ = ["bind_run_audit", "record_current_model_call"]
