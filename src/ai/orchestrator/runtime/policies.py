"""Task-execution policies: bounded retries, deadline calculation, and attempt idempotency."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.agents.result import AgentResult
from ai.shared.resilience.backoff import retry_delay_seconds


def task_attempt_key(run_id: str, task_id: str, attempt: int) -> str:
    """Return a deterministic key for one logical task attempt."""
    if not run_id.strip() or not task_id.strip() or attempt < 1:
        raise ValueError("run_id, task_id and a positive attempt are required")
    raw = f"{run_id.strip()}:{task_id.strip()}:{attempt}".encode()
    return f"attempt_{sha256(raw).hexdigest()[:24]}"


def task_idempotency_key(run_id: str, task_id: str) -> str:
    """Return one stable idempotency key shared by retries of the same task."""
    if not run_id.strip() or not task_id.strip():
        raise ValueError("run_id and task_id are required")
    raw = f"{run_id.strip()}:{task_id.strip()}".encode()
    return f"task_{sha256(raw).hexdigest()[:24]}"


class RetryPolicy(BaseModel):
    """Deterministic retry limits; backoff is calculated without sleeping here."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=2, ge=1, le=5)
    base_delay_seconds: float = Field(default=1.0, ge=0.0, le=60.0)
    max_delay_seconds: float = Field(default=30.0, ge=0.0, le=300.0)

    def can_retry(self, result: AgentResult, *, attempt: int) -> bool:
        """Return whether this result is eligible for another bounded attempt."""
        if attempt < 1 or attempt >= self.max_attempts or result.status != "error":
            return False
        if result.error_detail is not None:
            return result.error_detail.retryable
        return result.stop_reason == "timed_out"

    def delay_seconds(self, *, attempt: int) -> float:
        """Calculate capped exponential backoff for the next attempt."""
        if attempt < 1:
            raise ValueError("attempt must be positive")
        return retry_delay_seconds(
            attempt, base=self.base_delay_seconds, maximum=self.max_delay_seconds
        )


class TimeoutPolicy(BaseModel):
    """Bounded runtime deadlines; execution adapters enforce the returned values."""

    model_config = ConfigDict(frozen=True)

    run_seconds: float = Field(default=900.0, gt=0.0, le=86_400.0)
    round_seconds: float = Field(default=300.0, gt=0.0, le=3_600.0)
    task_seconds: float = Field(default=90.0, gt=0.0, le=900.0)

    def deadline(self, *, now: datetime | None = None, scope: str = "run") -> datetime:
        """Return an absolute UTC deadline for a run, round, or task."""
        duration = {
            "run": self.run_seconds,
            "round": self.round_seconds,
            "task": self.task_seconds,
        }.get(scope)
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


__all__ = ["RetryPolicy", "TimeoutPolicy", "task_attempt_key", "task_idempotency_key"]
