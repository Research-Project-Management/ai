"""Default tool registry builder for `editor_agent`."""

from __future__ import annotations

from ai.agents.editor.github.contracts import GitHubArtifactGateway
from ai.agents.editor.tools.analysis import build_analysis_tools
from ai.agents.editor.tools.clsi import build_clsi_tools
from ai.agents.editor.tools.contracts import EditorToolRegistry
from ai.agents.editor.tools.file_ops import build_file_tools
from ai.agents.editor.tools.github_sync import build_github_sync_tools
from ai.agents.editor.tools.patch import build_patch_tools
from ai.agents.editor.tools.table import build_table_tools
from ai.agents.editor.tools.write import build_write_tools


def build_default_editor_tool_registry(
    *,
    artifact_client: GitHubArtifactGateway | None = None,
) -> EditorToolRegistry:
    """Assemble file, analysis, CLSI, patch proposal, table, write, and GitHub sync tools."""
    return EditorToolRegistry(
        [
            *build_file_tools(),
            *build_analysis_tools(),
            *build_clsi_tools(),
            *build_patch_tools(),
            *build_table_tools(artifact_client=artifact_client),
            *build_write_tools(),
            *build_github_sync_tools(),
        ]
    )
