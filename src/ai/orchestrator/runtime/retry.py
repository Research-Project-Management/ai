"""Bounded retry policy for specialist task failures."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.agents.result import AgentResult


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
        return min(self.max_delay_seconds, self.base_delay_seconds * (2 ** (attempt - 1)))


__all__ = ["RetryPolicy"]
