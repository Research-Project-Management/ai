"""Default tool registry builder for `project_agent`."""

from __future__ import annotations

from ai.agents.project.capabilities.tools.analytics_commands import (
    build_analytics_tools,
)
from ai.agents.project.capabilities.tools.comments import build_comment_write_tools
from ai.agents.project.capabilities.tools.contracts import ProjectToolRegistry
from ai.agents.project.capabilities.tools.destructive_commands import (
    build_destructive_tools,
)
from ai.agents.project.capabilities.tools.labels import build_label_write_tools
from ai.agents.project.capabilities.tools.milestones import build_milestone_tools
from ai.agents.project.capabilities.tools.project_reads import build_project_read_tools
from ai.agents.project.capabilities.tools.relations import (
    build_relation_and_state_tools,
)
from ai.agents.project.capabilities.tools.status_updates import (
    build_status_update_tools,
)
from ai.agents.project.capabilities.tools.work_item_reads import (
    build_work_item_read_tools,
)
from ai.agents.project.capabilities.tools.work_items import build_work_item_write_tools


def build_default_project_tool_registry() -> ProjectToolRegistry:
    """Assemble Read, Analytics, Planning, Write, and HITL-Destructive commands."""
    return ProjectToolRegistry(
        [
            *build_project_read_tools(),
            *build_work_item_read_tools(),
            *build_analytics_tools(),
            *build_milestone_tools(),
            *build_status_update_tools(),
            *build_relation_and_state_tools(),
            *build_work_item_write_tools(),
            *build_comment_write_tools(),
            *build_label_write_tools(),
            *build_destructive_tools(),
        ]
    )
