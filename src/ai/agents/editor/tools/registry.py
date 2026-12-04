"""Default tool registry builder for `editor_agent`."""

from __future__ import annotations

from ai.agents.editor.github.contracts import GitHubArtifactGateway
from ai.agents.editor.tools.analysis import build_analysis_tools
from ai.agents.editor.tools.citations import build_citation_write_tools
from ai.agents.editor.tools.clsi import build_clsi_tools
from ai.agents.editor.tools.contracts import EditorToolRegistry
from ai.agents.editor.tools.file_ops import build_file_tools
from ai.agents.editor.tools.github_sync import build_github_sync_tools
from ai.agents.editor.tools.pages import build_page_write_tools
from ai.agents.editor.tools.patch import build_patch_tools
from ai.agents.editor.tools.review import build_review_write_tools
from ai.agents.editor.tools.table import build_table_tools


def build_default_editor_tool_registry(
    *,
    artifact_client: GitHubArtifactGateway | None = None,
) -> EditorToolRegistry:
    """Assemble file, analysis, CLSI, patch, table, page, citation, review, and GitHub tools."""
    return EditorToolRegistry(
        [
            *build_file_tools(),
            *build_analysis_tools(),
            *build_clsi_tools(),
            *build_patch_tools(),
            *build_table_tools(artifact_client=artifact_client),
            *build_page_write_tools(),
            *build_citation_write_tools(),
            *build_review_write_tools(),
            *build_github_sync_tools(),
        ]
    )
