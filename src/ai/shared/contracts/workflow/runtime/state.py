"""Runtime state and transition invariants."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai.shared.contracts.workflow.runtime.errors import RuntimeErrorCode, RuntimeTransitionError

RuntimePhase = Literal[
    "created", "admitted", "planning", "dispatched", "running", "collecting",
    "round_completed", "synthesizing", "completed", "failed", "timed_out", "cancelled",
]

TERMINAL_RUNTIME_PHASES: frozenset[RuntimePhase] = frozenset(
    {"completed", "failed", "timed_out", "cancelled"}
)

_ALLOWED_TRANSITIONS: dict[RuntimePhase, frozenset[RuntimePhase]] = {
    "created": frozenset({"admitted", "failed", "cancelled"}),
    "admitted": frozenset({"planning", "failed", "timed_out", "cancelled"}),
    "planning": frozenset({"dispatched", "synthesizing", "completed", "failed", "timed_out", "cancelled"}),
    "dispatched": frozenset({"running", "failed", "timed_out", "cancelled"}),
    "running": frozenset({"collecting", "failed", "timed_out", "cancelled"}),
    "collecting": frozenset({"round_completed", "failed", "timed_out", "cancelled"}),
    "round_completed": frozenset({"planning", "synthesizing", "failed", "timed_out", "cancelled"}),
    "synthesizing": frozenset({"planning", "completed", "failed", "timed_out", "cancelled"}),
    "completed": frozenset(), "failed": frozenset(), "timed_out": frozenset(), "cancelled": frozenset(),
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class RuntimeSnapshot(BaseModel):
    """Serializable current state of one workflow run."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(..., min_length=1)
    phase: RuntimePhase = "created"
    round_index: int = Field(default=0, ge=0)
    state_version: int = Field(default=0, ge=0)
    started_at: str = ""
    updated_at: str = ""
    reason: str = ""
    error_code: str | None = None

    @field_validator("phase", mode="before")
    @classmethod
    def normalize_phase(cls, value: object) -> object:
        """Read the pre-normalization execution phase from persisted checkpoints."""
        return "running" if value == "executing" else value

    @classmethod
    def start(cls, run_id: str) -> RuntimeSnapshot:
        now = _now()
        return cls(run_id=run_id, phase="admitted", started_at=now, updated_at=now)

    def transition(self, phase: RuntimePhase, *, reason: str = "", round_index: int | None = None, error_code: str | None = None) -> RuntimeSnapshot:
        if phase != self.phase and phase not in _ALLOWED_TRANSITIONS[self.phase]:
            code = RuntimeErrorCode.TERMINAL_STATE if self.phase in TERMINAL_RUNTIME_PHASES else RuntimeErrorCode.INVALID_TRANSITION
            raise RuntimeTransitionError(f"invalid runtime transition: {self.phase} -> {phase}", code=code)
        return self.model_copy(update={
            "phase": phase,
            "round_index": self.round_index if round_index is None else round_index,
            "state_version": self.state_version + 1,
            "updated_at": _now(),
            "reason": reason,
            "error_code": error_code,
        })


__all__ = ["RuntimePhase", "RuntimeSnapshot", "TERMINAL_RUNTIME_PHASES"]
