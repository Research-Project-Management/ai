"""Static identity metadata for the web-search agent."""

AGENT_NAME = "web_search_agent"
AGENT_DESCRIPTION = (
    "Searches the public internet, academic repositories (OpenAlex, arXiv, Crossref), "
    "and caller-provided URLs or scoped domains with SSRF-safe fetching and verified URL/DOI citations."
)
AGENT_CAPABILITIES = (
    "web_search",
    "scholar_search",
    "safe_url_fetch",
    "domain_scoping",
    "client_provided_sources",
    "grounded_citations",
)

__all__ = ["AGENT_CAPABILITIES", "AGENT_DESCRIPTION", "AGENT_NAME"]
