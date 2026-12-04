"""Default tool registry builder for `library_agent`."""

from __future__ import annotations

from ai.agents.library.tools.collections import build_collection_tools
from ai.agents.library.tools.contracts import LibraryToolRegistry
from ai.agents.library.tools.destructive import build_destructive_tools
from ai.agents.library.tools.notes import build_note_tools
from ai.agents.library.tools.organization import build_organization_tools
from ai.agents.library.tools.papers import build_paper_tools
from ai.agents.library.tools.read import build_read_tools


def build_default_tool_registry() -> LibraryToolRegistry:
    """Assemble the default 12-tool registry for `library_agent`."""
    return LibraryToolRegistry(
        (
            *build_read_tools(),
            *build_paper_tools(),
            *build_collection_tools(),
            *build_organization_tools(),
            *build_note_tools(),
            *build_destructive_tools(),
        )
    )
