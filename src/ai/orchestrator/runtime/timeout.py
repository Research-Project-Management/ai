"""Deadline calculations for orchestration runs and task attempts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field


class TimeoutPolicy(BaseModel):
    """Bounded runtime deadlines; execution adapters enforce the returned values."""

    model_config = ConfigDict(frozen=True)

    run_seconds: float = Field(default=900.0, gt=0.0, le=86_400.0)
    round_seconds: float = Field(default=300.0, gt=0.0, le=3_600.0)
    task_seconds: float = Field(default=90.0, gt=0.0, le=900.0)

    def deadline(self, *, now: datetime | None = None, scope: str = "run") -> datetime:
        """Return an absolute UTC deadline for a run, round, or task."""
        duration = {"run": self.run_seconds, "round": self.round_seconds, "task": self.task_seconds}.get(scope)
        if duration is None:
            raise ValueError(f"unsupported timeout scope: {scope}")
        active_now = now or datetime.now(UTC)
        if active_now.tzinfo is None:
            active_now = active_now.replace(tzinfo=UTC)
        return active_now + timedelta(seconds=duration)

    @staticmethod
    def remaining_seconds(deadline: datetime, *, now: datetime | None = None) -> float:
        """Return non-negative seconds remaining until a deadline."""
        active_now = now or datetime.now(UTC)
        if active_now.tzinfo is None:
            active_now = active_now.replace(tzinfo=UTC)
        return max(0.0, (deadline - active_now).total_seconds())


__all__ = ["TimeoutPolicy"]
