"""Checkpoint compatibility helpers for the root workflow state."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.shared.contracts.versioning import CURRENT_CONTRACT_SCHEMA_VERSION


def workflow_state_defaults(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return persisted-state fields that must exist for the current schema.

    Older LangGraph checkpoints may not contain fields introduced after their
    creation. Defaults are applied at the workflow boundary so node code can
    consume one canonical state shape without compatibility branches.
    """
    raw_version = state.get("workflow_schema_version")
    return {
        "workflow_schema_version": (
            raw_version
            if isinstance(raw_version, str) and raw_version.strip()
            else CURRENT_CONTRACT_SCHEMA_VERSION
        ),
        "coordination_status": state.get("coordination_status") or "bypass",
    }


__all__ = ["workflow_state_defaults"]
