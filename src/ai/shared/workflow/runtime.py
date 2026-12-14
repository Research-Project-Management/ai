"""Generic runtime lifecycle transitions shared by graph execution and API streaming."""

from __future__ import annotations

from typing import Any

from ai.shared.contracts.runtime import RuntimeEvent, RuntimePhase, RuntimeSnapshot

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
    reason: str = "",
    error_code: str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[RuntimeSnapshot, RuntimeEvent]:
    """Advance one lifecycle seam and return the snapshot plus its audit event."""
    current = (
        RuntimeSnapshot.model_validate(snapshot)
        if isinstance(snapshot, dict)
        else (snapshot or RuntimeSnapshot.start(run_id))
    )
    bridge = _BRIDGE_PHASES.get((current.phase, phase), (phase,))
    next_snapshot = current
    for intermediate in bridge:
        next_snapshot = next_snapshot.transition(
            intermediate,
            reason=reason if intermediate == phase else "runtime lifecycle bridge",
            round_index=round_index,
            error_code=error_code if intermediate == phase else None,
        )
    return next_snapshot, RuntimeEvent(
        run_id=next_snapshot.run_id,
        phase=next_snapshot.phase,
        name=f"runtime.{next_snapshot.phase}",
        sequence=sequence,
        round_index=next_snapshot.round_index,
        task_id=task_id,
        attempt=attempt,
        payload=payload or {},
        occurred_at=next_snapshot.updated_at,
    )


def coerce_runtime_snapshot(snapshot: RuntimeSnapshot | dict[str, Any]) -> RuntimeSnapshot:
    """Normalize checkpointed runtime data before lifecycle operations."""
    return RuntimeSnapshot.model_validate(snapshot) if isinstance(snapshot, dict) else snapshot


__all__ = ["advance_runtime", "coerce_runtime_snapshot"]
