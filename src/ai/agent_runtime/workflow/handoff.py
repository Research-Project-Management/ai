"""Read-only handoff projection for agent workflow states."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.shared.contracts.agents.handoff import AgentHandoff


def handoff_text(state: Mapping[str, Any]) -> str:
    """Return the canonical handoff text carried by an invocation contract."""
    value = state.get("handoff")
    if isinstance(value, AgentHandoff):
        return value.output.strip()
    if isinstance(value, Mapping):
        return str(value.get("output") or "").strip()
    return ""


__all__ = ["handoff_text"]
