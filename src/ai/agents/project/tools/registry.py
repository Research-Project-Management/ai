"""Default tool registry builder for `project_agent`."""

from __future__ import annotations

from ai.agents.project.tools.analytics_commands import build_analytics_tools
from ai.agents.project.tools.comments import build_comment_write_tools
from ai.agents.project.tools.contracts import ProjectToolRegistry
from ai.agents.project.tools.destructive_commands import build_destructive_tools
from ai.agents.project.tools.experiments import build_experiment_tools
from ai.agents.project.tools.labels import build_label_write_tools
from ai.agents.project.tools.milestones import build_milestone_tools
from ai.agents.project.tools.project_reads import build_project_read_tools
from ai.agents.project.tools.relations import build_relation_and_state_tools
from ai.agents.project.tools.status_updates import build_status_update_tools
from ai.agents.project.tools.work_item_reads import build_work_item_read_tools
from ai.agents.project.tools.work_items import build_work_item_write_tools


def build_default_project_tool_registry() -> ProjectToolRegistry:
    """Assemble Read, Analytics, Experiments, Planning, Write, and HITL-Destructive commands."""
    return ProjectToolRegistry(
        [
            *build_project_read_tools(),
            *build_work_item_read_tools(),
            *build_analytics_tools(),
            *build_experiment_tools(),
            *build_milestone_tools(),
            *build_status_update_tools(),
            *build_relation_and_state_tools(),
            *build_work_item_write_tools(),
            *build_comment_write_tools(),
            *build_label_write_tools(),
            *build_destructive_tools(),
        ]
    )
