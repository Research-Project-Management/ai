"""Default 16-tool registry builder for `experiment_agent` (Ring 1 — Application)."""

from __future__ import annotations

from ai.agents.experiment.capabilities.application.analytics_tools import build_analytics_tools
from ai.agents.experiment.capabilities.application.artifacts_tools import build_artifacts_tools
from ai.agents.experiment.capabilities.application.contracts import ExperimentToolRegistry
from ai.agents.experiment.capabilities.application.governance_tools import build_governance_tools
from ai.agents.experiment.capabilities.application.groups_tools import build_groups_tools
from ai.agents.experiment.capabilities.application.runs_tools import build_runs_tools


def build_default_experiment_tool_registry() -> ExperimentToolRegistry:
    """Assemble all 16 deep consolidated experiment tools across Groups, Runs, Analytics & Governance."""
    return ExperimentToolRegistry(
        [
            *build_groups_tools(),
            *build_runs_tools(),
            *build_analytics_tools(),
            *build_artifacts_tools(),
            *build_governance_tools(),
        ]
    )
