"""Shared bounded exponential retry delay calculation."""

from __future__ import annotations


def retry_delay_seconds(attempt: int, *, base: float = 0.25, maximum: float = 30.0) -> float:
    """Return the capped delay before retry number ``attempt + 1``."""
    if attempt < 1:
        raise ValueError("attempt must be positive")
    if base < 0 or maximum < 0:
        raise ValueError("retry delay limits must be non-negative")
    return min(maximum, base * (2 ** (attempt - 1)))


__all__ = ["retry_delay_seconds"]
