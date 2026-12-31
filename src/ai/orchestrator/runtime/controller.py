"""Single transition seam exposed to orchestrator nodes."""

from __future__ import annotations

from typing import Any

from ai.orchestrator.runtime.lifecycle import transition_runtime
from ai.shared.contracts.workflow.runtime import (
    RuntimeCommand,
    RuntimeEvent,
    RuntimePhase,
    RuntimeSnapshot,
)


class RuntimeController:
    """Apply runtime commands without leaking state bookkeeping into nodes."""

    def advance(
        self,
        snapshot: RuntimeSnapshot | dict[str, Any] | None,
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
        """Apply one phase transition through the canonical runtime seam."""
        return transition_runtime(
            snapshot,
            RuntimeCommand(
                run_id=run_id,
                phase=phase,
                sequence=sequence,
                round_index=round_index,
                task_id=task_id,
                attempt=attempt,
                idempotency_key=idempotency_key,
                reason=reason,
                error_code=error_code,
                payload=payload or {},
            ),
        )

    def update(
        self,
        state: dict[str, Any],
        *,
        run_id: str,
        phase: RuntimePhase,
        reason: str = "",
        round_index: int | None = None,
        sequence: int | None = None,
    ) -> dict[str, Any]:
        """Return reducer-ready state updates for a graph node."""
        snapshot, event = self.advance(
            state.get("runtime_snapshot"),
            run_id=run_id,
            phase=phase,
            sequence=(
                sequence
                if sequence is not None
                else len(state.get("runtime_events") or ()) + 1
            ),
            round_index=round_index,
            reason=reason,
        )
        return {"runtime_snapshot": snapshot, "runtime_events": [event]}


__all__ = ["RuntimeController"]
