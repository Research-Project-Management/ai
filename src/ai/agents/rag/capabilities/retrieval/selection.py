"""Canonical relevance selection policy for ranked RAG evidence."""

from __future__ import annotations

from dataclasses import dataclass

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.shared.retrieval.ordering import edge_priority_reorder


@dataclass(frozen=True, slots=True)
class RetrievalSelectionPolicy:
    """Explicit, validated policy for selecting evidence anchors after reranking."""

    absolute_floor: float = 0.0
    relative_ratio: float = 0.0
    max_items: int = 8
    min_keep: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.absolute_floor <= 1.0:
            raise ValueError("absolute_floor must be between 0 and 1")
        if not 0.0 <= self.relative_ratio <= 1.0:
            raise ValueError("relative_ratio must be between 0 and 1")
        if self.max_items < 0:
            raise ValueError("max_items must be non-negative")
        if self.min_keep < 0:
            raise ValueError("min_keep must be non-negative")


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Selected evidence plus bounded diagnostics for observability and tests."""

    repacked: tuple[RankedPassage, ...]
    ranked_desc: tuple[RankedPassage, ...]
    dropped_below_absolute: int
    dropped_below_relative: int


def select_ranked_passages(
    ranked_desc: tuple[RankedPassage, ...] | list[RankedPassage],
    policy: RetrievalSelectionPolicy,
) -> SelectionResult:
    """Apply absolute and relative floors without rescuing below-floor evidence."""
    if policy.max_items <= 0 or not ranked_desc:
        return SelectionResult((), (), len(ranked_desc), 0)

    above_absolute = [
        passage for passage in ranked_desc if passage.rerank_score >= policy.absolute_floor
    ]
    dropped_below_absolute = len(ranked_desc) - len(above_absolute)
    if not above_absolute:
        return SelectionResult((), (), dropped_below_absolute, 0)

    floor = policy.absolute_floor
    top_score = max(passage.rerank_score for passage in above_absolute)
    if policy.relative_ratio > 0.0 and top_score > 0.0:
        floor = max(floor, top_score * policy.relative_ratio)
    selected = [passage for passage in above_absolute if passage.rerank_score >= floor]
    dropped_below_relative = len(above_absolute) - len(selected)

    if policy.min_keep > 0 and len(selected) < policy.min_keep:
        selected_ids = {id(passage) for passage in selected}
        selected.extend(
            passage
            for passage in above_absolute
            if id(passage) not in selected_ids
        )
        selected = selected[: policy.min_keep]

    ranked = tuple(selected[: policy.max_items])
    return SelectionResult(
        repacked=edge_priority_reorder(ranked),
        ranked_desc=ranked,
        dropped_below_absolute=dropped_below_absolute,
        dropped_below_relative=dropped_below_relative,
    )


__all__ = [
    "RetrievalSelectionPolicy",
    "SelectionResult",
    "select_ranked_passages",
]
