"""Contract tests for the orchestrator runtime lifecycle."""

import pytest

from ai.shared.contracts.workflow.runtime import RuntimeSnapshot, RuntimeTransitionError


def test_runtime_snapshot_accepts_the_happy_path() -> None:
    snapshot = RuntimeSnapshot.start("run-1")
    for phase in (
        "planning",
        "dispatched",
        "running",
        "collecting",
        "round_completed",
        "synthesizing",
        "completed",
    ):
        snapshot = snapshot.transition(phase)

    assert snapshot.phase == "completed"
    assert snapshot.state_version == 7


def test_runtime_snapshot_rejects_skipping_execution_boundaries() -> None:
    snapshot = RuntimeSnapshot.start("run-1")

    with pytest.raises(RuntimeTransitionError, match="invalid runtime transition"):
        snapshot.transition("completed")


@pytest.mark.parametrize("terminal_phase", ["failed", "timed_out", "cancelled"])
def test_runtime_snapshot_terminal_failures_cannot_resume(terminal_phase: str) -> None:
    snapshot = RuntimeSnapshot.start("run-1").transition("planning")
    snapshot = snapshot.transition(terminal_phase, reason="test")

    with pytest.raises(RuntimeTransitionError, match="invalid runtime transition"):
        snapshot.transition("planning")
