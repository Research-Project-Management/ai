"""Cross-package contracts for durable orchestration runtime state."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

RuntimePhase = Literal[
    "created",
    "admitted",
    "planning",
    "dispatched",
    "running",
    "collecting",
    "round_completed",
    "synthesizing",
    "completed",
    "failed",
    "timed_out",
    "cancelled",
]

TERMINAL_RUNTIME_PHASES: frozenset[RuntimePhase] = frozenset(
    {"completed", "failed", "timed_out", "cancelled"}
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


_ALLOWED_TRANSITIONS: dict[RuntimePhase, frozenset[RuntimePhase]] = {
    "created": frozenset({"admitted", "failed", "cancelled"}),
    "admitted": frozenset({"planning", "failed", "timed_out", "cancelled"}),
    "planning": frozenset(
        {"dispatched", "synthesizing", "completed", "failed", "timed_out", "cancelled"}
    ),
    "dispatched": frozenset({"running", "failed", "timed_out", "cancelled"}),
    "running": frozenset({"collecting", "failed", "timed_out", "cancelled"}),
    "collecting": frozenset({"round_completed", "failed", "timed_out", "cancelled"}),
    "round_completed": frozenset({"planning", "synthesizing", "failed", "timed_out", "cancelled"}),
    "synthesizing": frozenset({"planning", "completed", "failed", "timed_out", "cancelled"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "timed_out": frozenset(),
    "cancelled": frozenset(),
}


class RuntimeTransitionError(ValueError):
    """Raised when a runtime phase transition violates the lifecycle contract."""


class RuntimeSnapshot(BaseModel):
    """Serializable run lifecycle snapshot stored alongside workflow state."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(..., min_length=1)
    phase: RuntimePhase = "created"
    round_index: int = Field(default=0, ge=0)
    state_version: int = Field(default=0, ge=0)
    started_at: str = ""
    updated_at: str = ""
    reason: str = ""
    error_code: str | None = None

    @classmethod
    def start(cls, run_id: str) -> RuntimeSnapshot:
        now = _now()
        return cls(run_id=run_id, phase="admitted", started_at=now, updated_at=now)

    def transition(
        self,
        phase: RuntimePhase,
        *,
        reason: str = "",
        round_index: int | None = None,
        error_code: str | None = None,
    ) -> RuntimeSnapshot:
        if phase != self.phase and phase not in _ALLOWED_TRANSITIONS[self.phase]:
            raise RuntimeTransitionError(f"invalid runtime transition: {self.phase} -> {phase}")
        return self.model_copy(
            update={
                "phase": phase,
                "round_index": self.round_index if round_index is None else round_index,
                "state_version": self.state_version + 1,
                "updated_at": _now(),
                "reason": reason,
                "error_code": error_code,
            }
        )


class RuntimeEvent(BaseModel):
    """Append-only event emitted at a runtime lifecycle seam."""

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


__all__ = [
    "TERMINAL_RUNTIME_PHASES",
    "RuntimeEvent",
    "RuntimePhase",
    "RuntimeSnapshot",
    "RuntimeTransitionError",
]
