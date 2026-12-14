"""Episodic timeline digest compilation and indexing for `rag_agent`."""

from __future__ import annotations

from collections.abc import Sequence

from ai.shared.contracts.knowledge import KnowledgeDocumentInput, KnowledgeStore
from ai.shared.contracts.knowledge_ports import TimelineDigestResult, TimelineEventInput


def build_timeline_digest_markdown(
    period_label: str,
    events: Sequence[TimelineEventInput],
    *,
    already_sorted: bool = False,
) -> str:
    """Render events chronologically into a compact episodic timeline digest."""
    ordered = (
        events
        if already_sorted
        else sorted(events, key=lambda item: (item.effective_at.strip(), item.source_id.strip()))
    )
    lines: list[str] = [f"# Project Timeline Digest: {period_label.strip()}"]
    for event in ordered:
        line = (
            f"- [{event.effective_at.strip()}] ({event.source_type.strip()}, "
            f"{event.lifecycle_status.strip().lower()}) **{event.title.strip()}** "
            f"[`{event.source_id.strip()}`]: {event.summary.strip()}"
        )
        if event.supersedes_source_id and event.supersedes_source_id.strip():
            line += f" (Supersedes: `{event.supersedes_source_id.strip()}`)"
        lines.append(line)
    return "\n".join(lines) + "\n"


async def upsert_timeline_digest(
    store: KnowledgeStore,
    *,
    space_id: str,
    digest_source_id: str,
    period_label: str,
    events: Sequence[TimelineEventInput],
) -> TimelineDigestResult:
    """Validate events, compile chronological Markdown, and index as `timeline_digest`."""
    clean_space = space_id.strip()
    clean_digest_id = digest_source_id.strip()
    clean_period = period_label.strip()
    if not clean_space or not clean_digest_id or not clean_period:
        raise ValueError("space_id, digest_source_id, and period_label must be non-empty")
    if not events:
        raise ValueError("At least one TimelineEventInput is required to build a timeline digest")

    ordered = sorted(events, key=lambda item: (item.effective_at.strip(), item.source_id.strip()))
    latest_effective_at = ordered[-1].effective_at.strip()
    markdown = build_timeline_digest_markdown(clean_period, ordered, already_sorted=True)
    chunks_indexed = await store.upsert(
        KnowledgeDocumentInput(
            space_id=clean_space,
            source_type="timeline_digest",
            source_id=clean_digest_id,
            title=f"Project Timeline Digest: {clean_period}",
            content=markdown,
            metadata={
                "valid_from": latest_effective_at,
                "effective_at": latest_effective_at,
                "lifecycle_status": "active",
                "period_label": clean_period,
                "events_count": len(ordered),
            },
        )
    )
    return TimelineDigestResult(
        space_id=clean_space,
        digest_source_id=clean_digest_id,
        period_label=clean_period,
        events_included=len(ordered),
        chunks_indexed=chunks_indexed,
        markdown=markdown,
    )


__all__ = [
    "TimelineDigestResult",
    "TimelineEventInput",
    "build_timeline_digest_markdown",
    "upsert_timeline_digest",
]
