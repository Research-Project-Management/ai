"""Static identity metadata for the editor agent."""

AGENT_NAME = "editor_agent"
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
