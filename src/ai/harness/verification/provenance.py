"""Cross-agent provenance & citation integrity gate."""

from __future__ import annotations

from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.citation_integrity import sanitize_citation_markers
from ai.shared.contracts.output import DraftOutput


def apply_citation_provenance_gate(
    draft: DraftOutput,
    *,
    enabled: bool = True,
) -> tuple[DraftOutput, int]:
    """Deduplicate citations and strip phantom `[[cite:N]]` markers; return `(draft, stripped_count)`."""
    if not enabled:
        return draft, 0
    seen: set[tuple[int | None, str, str | None, int | None, str | None, str]] = set()
    unique: list[CitationItem] = []
    for cite in draft.citations:
        if not cite.source_id.strip():
            continue
        key = (
            cite.index,
            cite.source_id,
            cite.evidence_id,
            cite.page,
            cite.locator,
            cite.snippet,
        )
        if key not in seen:
            seen.add(key)
            unique.append(cite)

    valid_indices = frozenset(
        cite.index if cite.index is not None else idx for idx, cite in enumerate(unique, start=1)
    )
    cleaned_text, _, phantom_count = sanitize_citation_markers(
        draft.content,
        valid_indices=valid_indices,
    )
    return (
        draft.model_copy(
            update={
                "content": cleaned_text,
                "citations": tuple(unique),
            }
        ),
        phantom_count,
    )


__all__ = ["apply_citation_provenance_gate"]
