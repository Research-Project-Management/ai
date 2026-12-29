"""Compatibility tests for persisted root workflow state."""

from ai.shared.contracts.versioning import CURRENT_CONTRACT_SCHEMA_VERSION
from ai.shared.contracts.workflow.state_defaults import workflow_state_defaults


def test_missing_workflow_schema_version_uses_current_contract() -> None:
    assert workflow_state_defaults({}) == {
        "workflow_schema_version": CURRENT_CONTRACT_SCHEMA_VERSION,
        "coordination_status": "bypass",
    }


def test_existing_workflow_schema_version_is_preserved_for_migration() -> None:
    assert workflow_state_defaults({"workflow_schema_version": "1"}) == {
        "workflow_schema_version": "1",
        "coordination_status": "bypass",
    }


def test_existing_coordination_status_is_preserved() -> None:
    assert (
        workflow_state_defaults({"coordination_status": "ready"})["coordination_status"] == "ready"
    )
