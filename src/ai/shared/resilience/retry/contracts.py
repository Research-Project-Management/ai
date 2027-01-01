"""Immutable retry policy contract."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.resilience.backoff import retry_delay_seconds


class RetryConfig(BaseModel):
    """Bounded retry configuration; it never owns error classification."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=1, ge=1, le=6)
    base_delay_seconds: float = Field(default=0.25, ge=0.0, le=60.0)
    max_delay_seconds: float = Field(default=2.0, ge=0.0, le=300.0)

    def delay_seconds(self, *, attempt: int) -> float:
        """Return the delay before the next attempt after ``attempt`` failed."""
        return retry_delay_seconds(
            attempt,
            base=self.base_delay_seconds,
            maximum=self.max_delay_seconds,
        )

    def worst_case_seconds(self, *, attempt_timeout_seconds: float) -> float:
        """Bound all attempts plus their backoff delays."""
        if attempt_timeout_seconds < 0:
            raise ValueError("attempt timeout must be non-negative")
        return attempt_timeout_seconds * self.max_attempts + sum(
            self.delay_seconds(attempt=attempt) for attempt in range(1, self.max_attempts)
        )


__all__ = ["RetryConfig"]
