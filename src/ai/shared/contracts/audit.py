"""Model-visible audit record contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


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
    prompt_id: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None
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


__all__ = ["AuditMessage", "ModelCallRecord", "RunAuditStore"]
