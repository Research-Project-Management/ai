"""Default tool registry builder for `project_agent`."""

from __future__ import annotations

from ai.agents.project.tools.analytics_commands import build_analytics_tools
from ai.agents.project.tools.comments import build_comment_write_tools
from ai.agents.project.tools.contracts import ProjectToolRegistry
from ai.agents.project.tools.destructive_commands import build_destructive_tools
from ai.agents.project.tools.labels import build_label_write_tools
from ai.agents.project.tools.read_commands import build_read_tools
from ai.agents.project.tools.work_items import build_work_item_write_tools


def build_default_project_tool_registry() -> ProjectToolRegistry:
    """Assemble Read, Analytics, Write, and HITL-Destructive Project commands."""
    return ProjectToolRegistry(
        [
            *build_read_tools(),
            *build_analytics_tools(),
            *build_work_item_write_tools(),
            *build_comment_write_tools(),
            *build_label_write_tools(),
            *build_destructive_tools(),
        ]
    )
