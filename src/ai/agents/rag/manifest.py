"""Static identity metadata for the RAG agent."""

AGENT_NAME = "rag_agent"
AGENT_DESCRIPTION = (
    "Searches and answers questions grounded in uploaded documents, PDFs, DOCX files, "
    "and Markdown notes inside the current Space with inline citations."
)
AGENT_CAPABILITIES = (
    "hybrid_search",
    "rerank",
    "crag",
    "grounded_citations",
)

__all__ = ["AGENT_CAPABILITIES", "AGENT_DESCRIPTION", "AGENT_NAME"]
