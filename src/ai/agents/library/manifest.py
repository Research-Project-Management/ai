"""Static identity metadata for the library agent."""

from ai.shared.contracts.agents.registry import AgentName

AGENT_NAME = AgentName.LIBRARY.value
AGENT_DESCRIPTION = (
    "Searches and summarizes structured papers/stats/collections/tags/notes in the user's Flux "
    "Library, checks duplicates/retractions, formats citations (APA/IEEE/BibTeX), adds papers "
    "by DOI/arXiv/URL, organizes items, and safely trashes or merges duplicates with confirmation."
)
AGENT_CAPABILITIES = (
    "library_search",
    "library_stats",
    "citations",
    "curation",
    "hitl_actions",
)

__all__ = ["AGENT_CAPABILITIES", "AGENT_DESCRIPTION", "AGENT_NAME"]
