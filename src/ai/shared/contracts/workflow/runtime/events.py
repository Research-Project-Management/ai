"""Append-only runtime lifecycle event contract."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.workflow.runtime.state import RuntimePhase


def _now() -> str:
    return datetime.now(UTC).isoformat()


class RuntimeEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex}")
    run_id: str = Field(..., min_length=1)
    phase: RuntimePhase
    name: str = Field(..., min_length=1)
    sequence: int = Field(default=0, ge=0)
    round_index: int = Field(default=0, ge=0)
    task_id: str | None = None
    attempt: int = Field(default=0, ge=0)
    idempotency_key: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    occurred_at: str = Field(default_factory=_now)


__all__ = ["RuntimeEvent"]
