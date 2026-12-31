"""Tests for canonical root workflow defaults."""

from ai.shared.contracts.versioning import CURRENT_CONTRACT_SCHEMA_VERSION
from ai.shared.contracts.workflow.state_defaults import workflow_defaults


def test_workflow_defaults_use_current_contract() -> None:
    assert workflow_defaults() == {
        "workflow_schema_version": CURRENT_CONTRACT_SCHEMA_VERSION,
        "coordination_status": "bypass",
    }


def test_workflow_defaults_start_without_coordination() -> None:
    assert workflow_defaults()["coordination_status"] == "bypass"
