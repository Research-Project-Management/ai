"""Immutable timeout value objects."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum


class TimeoutScope(StrEnum):
    REQUEST = "request"
    ORCHESTRATOR = "orchestrator"
    SPECIALIST = "specialist"
    LLM = "llm"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class TimeoutBudget:
    """Monotonic deadline carried through every nested execution seam."""

    deadline_at: float
    scope: TimeoutScope

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline_at - time.monotonic())

    def child(self, seconds: float, scope: TimeoutScope) -> TimeoutBudget:
        if seconds < 0:
            raise ValueError("timeout budget must be non-negative")
        return TimeoutBudget(
            deadline_at=min(self.deadline_at, time.monotonic() + seconds),
            scope=scope,
        )


__all__ = ["TimeoutBudget", "TimeoutScope"]
