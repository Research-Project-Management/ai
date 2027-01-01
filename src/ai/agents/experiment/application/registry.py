"""Default 16-tool registry builder for `experiment_agent` (Ring 1 — Application)."""

from __future__ import annotations

from ai.agents.experiment.application.analytics_tools import build_analytics_tools
from ai.agents.experiment.application.artifacts_tools import build_artifacts_tools
from ai.agents.experiment.application.capsules_tools import build_capsule_tools
from ai.agents.experiment.application.contracts import ExperimentToolRegistry
from ai.agents.experiment.application.export_tools import build_export_tools
from ai.agents.experiment.application.governance_tools import build_governance_tools
from ai.agents.experiment.application.groups_tools import build_groups_tools
from ai.agents.experiment.application.runs_tools import build_runs_tools


def build_default_experiment_tool_registry() -> ExperimentToolRegistry:
    """Assemble all 16 deep consolidated experiment tools across Groups, Runs, Analytics & Governance."""
    return ExperimentToolRegistry(
        [
            *build_groups_tools(),
            *build_runs_tools(),
            *build_analytics_tools(),
            *build_artifacts_tools(),
            *build_governance_tools(),
            *build_export_tools(),
            *build_capsule_tools(),
        ]
    )
