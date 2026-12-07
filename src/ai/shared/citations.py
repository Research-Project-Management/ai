"""Re-export of canonical citation formatting and provenance mapping contracts."""

from ai.shared.contracts.citations import (
    CITATION_INSTRUCTIONS,
    extract_cited_indices,
    format_citation_snippet,
    format_evidence_tag,
    remap_citation_markers,
    sanitize_citation_markers,
    select_indexed_citations,
)

__all__ = [
    "CITATION_INSTRUCTIONS",
    "extract_cited_indices",
    "format_citation_snippet",
    "format_evidence_tag",
    "remap_citation_markers",
    "sanitize_citation_markers",
    "select_indexed_citations",
]
