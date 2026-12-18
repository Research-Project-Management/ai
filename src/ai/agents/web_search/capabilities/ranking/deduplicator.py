"""URL canonicalization and cross-provider DOI / arXiv / URL deduplication."""

from collections.abc import Sequence

from ai.agents.web_search.capabilities.fetch.extractor import (
    extract_academic_identifiers,
)
from ai.agents.web_search.capabilities.search.contracts import SearchHit
from ai.agents.web_search.capabilities.search.scholar_parsers import normalize_doi
from ai.agents.web_search.capabilities.search.scope import (
    canonicalize_url,
    strip_arxiv_version,
)


def compute_canonical_id(
    *,
    url: str,
    doi: str | None = None,
    arxiv_id: str | None = None,
) -> str:
    """Compute a unified identity key so Web and Scholar hits collapse cleanly."""
    clean_doi = normalize_doi(doi) or ""
    clean_arxiv = (arxiv_id or "").strip().lower()

    if not clean_doi or not clean_arxiv:
        derived = extract_academic_identifiers(url)
        clean_doi = clean_doi or (derived.doi or "")
        clean_arxiv = clean_arxiv or (derived.arxiv_id or "")

    if clean_doi:
        return f"doi:{clean_doi}"
    if clean_arxiv:
        return f"arxiv:{strip_arxiv_version(clean_arxiv)}"
    return canonicalize_url(url) or url.strip()


def _merge_hits(primary: SearchHit, incoming: SearchHit) -> SearchHit:
    better_content = (
        incoming.content if len(incoming.content) > len(primary.content) else primary.content
    )
    better_snippet = (
        incoming.snippet if len(incoming.snippet) > len(primary.snippet) else primary.snippet
    )
    better_authors = (
        incoming.authors if len(incoming.authors) > len(primary.authors) else primary.authors
    )
    better_category = (
        "scholar" if (primary.category == "scholar" or incoming.category == "scholar") else "web"
    )
    better_url = (
        incoming.url
        if primary.category == "web" and incoming.category == "scholar"
        else primary.url
    )
    better_title = incoming.title if len(incoming.title) > len(primary.title) else primary.title
    better_citations = (
        max(primary.citation_count, incoming.citation_count)
        if primary.citation_count is not None and incoming.citation_count is not None
        else (
            primary.citation_count
            if primary.citation_count is not None
            else incoming.citation_count
        )
    )
    return SearchHit(
        provider=f"{primary.provider},{incoming.provider}"
        if incoming.provider not in primary.provider.split(",")
        else primary.provider,
        category=better_category,
        title=better_title,
        url=better_url,
        snippet=better_snippet,
        content=better_content,
        doi=primary.doi or incoming.doi,
        arxiv_id=primary.arxiv_id or incoming.arxiv_id,
        pmid=primary.pmid or incoming.pmid,
        authors=better_authors,
        published_year=primary.published_year or incoming.published_year,
        citation_count=better_citations,
        open_access_pdf_url=primary.open_access_pdf_url or incoming.open_access_pdf_url,
        score=max(primary.score, incoming.score),
    )


def deduplicate_hits(hits: Sequence[SearchHit]) -> list[SearchHit]:
    """Collapse duplicates across providers while merging scholarly & web metadata."""
    merged: dict[str, SearchHit] = {}
    order: list[str] = []
    for hit in hits:
        key = compute_canonical_id(url=hit.url, doi=hit.doi, arxiv_id=hit.arxiv_id)
        if key not in merged:
            merged[key] = hit
            order.append(key)
        else:
            merged[key] = _merge_hits(merged[key], hit)
    return [merged[key] for key in order]


__all__ = [
    "canonicalize_url",
    "compute_canonical_id",
    "deduplicate_hits",
    "strip_arxiv_version",
]
