"""Static identity metadata for the editor agent."""

from ai.shared.contracts.agents.registry import AgentName

AGENT_NAME = AgentName.EDITOR.value
AGENT_DESCRIPTION = (
    "Creates new LaTeX pages/articles (`create_page`) and reads multi-file LaTeX/.bib pages, "
    "understands cursor/selection/compile diagnostics, explains mathematical or LaTeX sections, "
    "checks citations/labels/lint rules, and proposes anchor-verified LaTeX diff patches for "
    "interactive CodeMirror review."
)
AGENT_CAPABILITIES = (
    "page_creation",
    "latex_editing",
    "latex_debugging",
    "page_navigation",
    "patch_proposal",
    "citation_inspection",
)

__all__ = ["AGENT_CAPABILITIES", "AGENT_DESCRIPTION", "AGENT_NAME"]
