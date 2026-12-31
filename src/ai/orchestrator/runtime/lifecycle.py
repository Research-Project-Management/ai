"""Runtime state-machine operations for one orchestrated run."""

from __future__ import annotations

from typing import Any

from ai.shared.contracts.workflow.runtime import (
    RuntimeCommand,
    RuntimeErrorCode,
    RuntimeEvent,
    RuntimePhase,
    RuntimeSnapshot,
    RuntimeTransitionError,
)

_BRIDGE_PHASES: dict[tuple[RuntimePhase, RuntimePhase], tuple[RuntimePhase, ...]] = {
    ("admitted", "dispatched"): ("planning", "dispatched"),
    ("admitted", "synthesizing"): ("planning", "synthesizing"),
    ("admitted", "completed"): ("planning", "synthesizing", "completed"),
    ("planning", "running"): ("dispatched", "running"),
    ("planning", "collecting"): ("dispatched", "running", "collecting"),
    ("planning", "round_completed"): (
        "dispatched",
        "running",
        "collecting",
        "round_completed",
    ),
    ("planning", "completed"): ("synthesizing", "completed"),
    ("running", "synthesizing"): ("collecting", "round_completed", "synthesizing"),
    ("synthesizing", "running"): ("planning", "dispatched", "running"),
    ("running", "completed"): (
        "collecting",
        "round_completed",
        "synthesizing",
        "completed",
    ),
    ("collecting", "completed"): ("round_completed", "synthesizing", "completed"),
    ("round_completed", "completed"): ("synthesizing", "completed"),
}


def advance_runtime(
    snapshot: RuntimeSnapshot | None,
    *,
    run_id: str,
    phase: RuntimePhase,
    sequence: int = 0,
    round_index: int | None = None,
    task_id: str | None = None,
    attempt: int = 0,
    idempotency_key: str | None = None,
    reason: str = "",
    error_code: str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[RuntimeSnapshot, RuntimeEvent]:
    """Apply a requested lifecycle phase and emit its runtime event."""
    return transition_runtime(
        snapshot,
        RuntimeCommand(
            run_id=run_id,
            phase=phase,
            sequence=sequence,
            round_index=round_index,
            task_id=task_id,
            attempt=attempt,
            reason=reason,
            error_code=error_code,
            idempotency_key=idempotency_key,
            payload=payload or {},
        ),
    )


def transition_runtime(
    snapshot: RuntimeSnapshot | dict[str, Any] | None,
    command: RuntimeCommand,
) -> tuple[RuntimeSnapshot, RuntimeEvent]:
    """Apply one validated runtime command and emit its resulting event."""
    current = (
        RuntimeSnapshot.model_validate(snapshot)
        if isinstance(snapshot, dict)
        else (snapshot or RuntimeSnapshot.start(command.run_id))
    )
    if current.run_id != command.run_id:
        raise RuntimeTransitionError(
            f"runtime run mismatch: {current.run_id} != {command.run_id}",
            code=RuntimeErrorCode.RUN_MISMATCH,
        )

    phases = _BRIDGE_PHASES.get((current.phase, command.phase), (command.phase,))
    next_snapshot = current
    for phase in phases:
        next_snapshot = next_snapshot.transition(
            phase,
            reason=command.reason if phase == command.phase else "runtime lifecycle bridge",
            round_index=command.round_index,
            error_code=command.error_code if phase == command.phase else None,
        )
    return next_snapshot, RuntimeEvent(
        run_id=next_snapshot.run_id,
        phase=next_snapshot.phase,
        name=f"runtime.{next_snapshot.phase}",
        sequence=command.sequence,
        round_index=next_snapshot.round_index,
        task_id=command.task_id,
        attempt=command.attempt,
        idempotency_key=command.idempotency_key,
        payload=command.payload,
        occurred_at=next_snapshot.updated_at,
    )


def coerce_runtime_snapshot(snapshot: RuntimeSnapshot | dict[str, Any]) -> RuntimeSnapshot:
    """Normalize checkpointed runtime data before lifecycle operations."""
    return RuntimeSnapshot.model_validate(snapshot) if isinstance(snapshot, dict) else snapshot


__all__ = ["advance_runtime", "coerce_runtime_snapshot", "transition_runtime"]
