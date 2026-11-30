"""Compatibility re-export of canonical citation utilities from `ai.shared.citations`."""

from ai.shared.citations import (
    CITATION_INSTRUCTIONS,
    extract_cited_indices,
    format_evidence_tag,
    remap_citation_markers,
    sanitize_citation_markers,
    select_indexed_citations,
)

__all__ = [
    "CITATION_INSTRUCTIONS",
    "extract_cited_indices",
    "format_evidence_tag",
    "remap_citation_markers",
    "sanitize_citation_markers",
    "select_indexed_citations",
]
