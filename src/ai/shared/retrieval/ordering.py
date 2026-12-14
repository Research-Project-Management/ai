"""Distractor filtering (Chroma Context Rot 2025) and edge-priority U-shape ordering (Liu 2024)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

DEFAULT_RELATIVE_CUTOFF: Final[float] = 0.45
DEFAULT_MAX_EVIDENCE: Final[int] = 12


def filter_distractors[T](
    items_desc: Sequence[T],
    *,
    score_fn: Callable[[T], float],
    min_score: float = 0.0,
    relative_ratio: float = DEFAULT_RELATIVE_CUTOFF,
    max_items: int = DEFAULT_MAX_EVIDENCE,
    min_keep: int = 0,
) -> tuple[T, ...]:
    """Filter low-relevance distractors in O(N) using both absolute and relative score floors.

    Per Chroma (2025) & Liu et al. (TACL 2024), dropping weak distractors and capping K <= 12
    prevents context rot and reader saturation.
    """
    if max_items <= 0 or not items_desc:
        return ()

    above_abs = [item for item in items_desc if score_fn(item) >= min_score]
    if not above_abs:
        return ()

    if relative_ratio > 0.0:
        top_score = max(score_fn(item) for item in above_abs)
        if top_score > 0.0:
            floor = max(min_score, top_score * relative_ratio)
            kept = [item for item in above_abs if score_fn(item) >= floor]
        else:
            kept = above_abs
    else:
        kept = above_abs

    if min_keep > 0 and len(kept) < min_keep:
        kept_ids = {id(item) for item in kept}
        kept = [*kept, *(item for item in above_abs if id(item) not in kept_ids)][:min_keep]
    return tuple(kept[:max_items])


def edge_priority_reorder[T](items_desc: Sequence[T]) -> tuple[T, ...]:
    """Reorder descending-relevance items into U-shape edge priority in O(N).

    Example: `[1, 2, 3, 4, 5, 6]` -> `(1, 3, 5, 6, 4, 2)` so the strongest items occupy
    the primacy (start) and recency (end) positions while weaker items sit in the middle.
    """
    if len(items_desc) <= 2:
        return tuple(items_desc)
    left = list(items_desc[0::2])
    right = list(reversed(items_desc[1::2]))
    return tuple(left + right)


def pack_evidence[T](
    items_desc: Sequence[T],
    *,
    score_fn: Callable[[T], float],
    min_score: float = 0.0,
    relative_ratio: float = DEFAULT_RELATIVE_CUTOFF,
    max_items: int = DEFAULT_MAX_EVIDENCE,
    min_keep: int = 0,
) -> tuple[tuple[T, ...], tuple[T, ...]]:
    """Filter distractors and return `(edge_priority_ordered, filtered_descending)`."""
    filtered_desc = filter_distractors(
        items_desc,
        score_fn=score_fn,
        min_score=min_score,
        relative_ratio=relative_ratio,
        max_items=max_items,
        min_keep=min_keep,
    )
    return edge_priority_reorder(filtered_desc), filtered_desc
