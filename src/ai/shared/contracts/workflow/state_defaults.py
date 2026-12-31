"""Canonical defaults for a new root workflow turn."""

from __future__ import annotations

from typing import Any

from ai.shared.contracts.versioning import CURRENT_CONTRACT_SCHEMA_VERSION


def workflow_defaults() -> dict[str, Any]:
    """Return the required initial fields for the current workflow contract."""
    return {
        "workflow_schema_version": CURRENT_CONTRACT_SCHEMA_VERSION,
        "coordination_status": "bypass",
    }


__all__ = ["workflow_defaults"]
