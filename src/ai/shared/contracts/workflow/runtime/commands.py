"""Commands accepted by the runtime lifecycle."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.workflow.runtime.state import RuntimePhase


class RuntimeCommand(BaseModel):
    """Immutable request to advance one run to a target phase."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(..., min_length=1)
    phase: RuntimePhase
    sequence: int = Field(default=0, ge=0)
    round_index: int | None = Field(default=None, ge=0)
    task_id: str | None = None
    attempt: int = Field(default=0, ge=0)
    idempotency_key: str | None = None
    reason: str = ""
    error_code: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


__all__ = ["RuntimeCommand"]
