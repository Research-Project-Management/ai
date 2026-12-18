"""Project tool undo policy coverage."""

from __future__ import annotations

from ai.agents.project.capabilities.tools.registry import (
    build_default_project_tool_registry,
)


def test_every_project_write_declares_undo_policy() -> None:
    registry = build_default_project_tool_registry()
    writes = [spec for spec in registry.specs if spec.risk_tier != "read"]

    assert writes
    assert all(spec.undo_policy in {"reversible", "irreversible", "conditional"} for spec in writes)


def test_read_tools_do_not_advertise_undo_policy() -> None:
    registry = build_default_project_tool_registry()

    assert all(spec.undo_policy is None for spec in registry.specs if spec.risk_tier == "read")
