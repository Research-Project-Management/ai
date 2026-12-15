"""Adapters from generic grounding evidence to citation transport."""

from ai.shared.citations.snippets import format_citation_snippet
from ai.shared.contracts.citation import CitationItem

from .evidence import Evidence


def to_citation(evidence: Evidence, *, index: int | None = None) -> CitationItem:
    return CitationItem(
        index=index,
        source_id=evidence.locator.source_id,
        evidence_id=evidence.evidence_id,
        source_version=evidence.locator.source_version,
        source_revision=evidence.locator.source_revision,
        content_hash=evidence.locator.content_hash,
        ingestion_version=evidence.locator.ingestion_version,
        locator=evidence.locator.locator,
        evidence_type=evidence.evidence_type,
        extraction_quality=evidence.extraction_quality,
        title=evidence.title,
        url=evidence.url,
        page=evidence.locator.page,
        snippet=format_citation_snippet(evidence.content),
    )
