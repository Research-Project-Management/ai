"""Request deadline helpers shared by orchestration and provider adapters."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

REQUEST_DEADLINE_KEY = "request_deadline_at"


def deadline_from_config(config: RunnableConfig | None) -> float | None:
    """Read the monotonic request deadline carried by a runnable config."""
    if not config:
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    raw = configurable.get(REQUEST_DEADLINE_KEY)
    return float(raw) if isinstance(raw, (int, float)) else None


def remaining_seconds(config: RunnableConfig | None) -> float | None:
    """Return positive seconds remaining, or zero when the deadline is exhausted."""
    deadline = deadline_from_config(config)
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def with_deadline(config: RunnableConfig, timeout_seconds: float) -> RunnableConfig:
    """Return a config carrying one monotonic deadline for the complete request."""
    configurable: dict[str, Any] = dict(config.get("configurable") or {})
    configurable[REQUEST_DEADLINE_KEY] = time.monotonic() + max(0.1, timeout_seconds)
    return {**config, "configurable": configurable}


__all__ = ["REQUEST_DEADLINE_KEY", "deadline_from_config", "remaining_seconds", "with_deadline"]
