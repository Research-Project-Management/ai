"""Quality rules for summaries before they enter workflow state."""

from __future__ import annotations

from collections.abc import Iterable

from ai.shared.contracts.history.session import SessionSummary


def validate_summary(summary: SessionSummary, *, max_chars: int) -> SessionSummary:
    """Reject summaries that are empty, oversized, or internally inconsistent."""
    if not summary.text.strip():
        raise ValueError("summary text must not be empty")
    if len(summary.text) > max_chars:
        raise ValueError("summary text exceeds the configured character budget")
    refs = _unique_nonempty(summary.source_refs)
    if refs != summary.source_refs:
        raise ValueError("summary source_refs must be unique and non-empty")
    return summary


def _unique_nonempty(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        clean = value.strip()
        if not clean or clean in seen:
            return ()
        seen.add(clean)
        result.append(clean)
    return tuple(result)


__all__ = ["validate_summary"]
