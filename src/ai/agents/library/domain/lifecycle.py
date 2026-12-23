"""Library item lifecycle rules owned by the Library domain."""

from __future__ import annotations

from typing import Literal

LibraryItemState = Literal[
    "candidate",
    "proposed",
    "importing",
    "normalized",
    "identified",
    "deduplicated",
    "persisted",
    "organized",
    "annotated",
    "indexed",
    "used",
    "reviewed",
    "archived",
    "trashed",
    "restored",
    "merged",
]


class InvalidLibraryTransition(ValueError):
    """Raised when an item skips a declared lifecycle transition."""


_ITEM_TRANSITIONS: dict[str | None, frozenset[str]] = {
    None: frozenset({"candidate", "proposed", "importing"}),
    "candidate": frozenset({"proposed", "importing", "trashed"}),
    "proposed": frozenset({"importing", "trashed"}),
    "importing": frozenset({"normalized", "identified", "trashed"}),
    "normalized": frozenset({"identified", "trashed"}),
    "identified": frozenset({"deduplicated", "persisted", "trashed"}),
    "deduplicated": frozenset({"persisted", "merged", "trashed"}),
    "persisted": frozenset({"organized", "annotated", "indexed", "used", "trashed"}),
    "organized": frozenset({"annotated", "indexed", "used", "reviewed", "trashed"}),
    "annotated": frozenset({"indexed", "used", "reviewed", "trashed"}),
    "indexed": frozenset({"used", "reviewed", "trashed"}),
    "used": frozenset({"reviewed", "trashed"}),
    "reviewed": frozenset({"archived", "trashed"}),
    "archived": frozenset({"restored", "trashed"}),
    "trashed": frozenset({"restored"}),
    "restored": frozenset({"organized", "indexed", "used", "reviewed", "trashed"}),
    "merged": frozenset({"trashed"}),
}


def advance_item_state(current: str | None, target: LibraryItemState) -> LibraryItemState:
    """Validate one item lifecycle transition and return its target state."""
    allowed = _ITEM_TRANSITIONS.get(current)
    if allowed is None or target not in allowed:
        raise InvalidLibraryTransition(
            f"Invalid Library item transition: {current!r} -> {target!r}"
        )
    return target


__all__ = ["InvalidLibraryTransition", "LibraryItemState", "advance_item_state"]
