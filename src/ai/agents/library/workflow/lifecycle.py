"""Canonical Library operation and item lifecycle contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

LibraryOperationKind = Literal[
    "search",
    "get",
    "import",
    "organize",
    "annotate",
    "cite",
    "archive",
    "restore",
    "merge",
    "trash",
]
LibraryOperationStatus = Literal[
    "received",
    "planning",
    "awaiting_confirmation",
    "executing",
    "accepted",
    "queued",
    "processing",
    "verifying",
    "completed",
    "partially_completed",
    "needs_clarification",
    "rejected",
    "failed",
]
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


class LibraryOperation(BaseModel):
    """Durable identity and outcome contract for one Library request."""

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(..., min_length=1)
    operation_id: str = Field(..., min_length=1)
    user_id: str = ""
    space_id: str = ""
    kind: LibraryOperationKind = "search"
    status: LibraryOperationStatus = "received"
    verified: bool = False
    affected_item_ids: tuple[str, ...] = ()
    error: str | None = None


class LibraryLifecycleEvent(BaseModel):
    """Auditable state transition for a Library item or operation."""

    model_config = ConfigDict(frozen=True)

    operation_id: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    from_state: str | None = None
    to_state: str
    reason: str = ""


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
        raise InvalidLibraryTransition(f"Invalid Library item transition: {current!r} -> {target!r}")
    return target


def verify_observations(observations: list[dict[str, object]]) -> tuple[bool, str | None]:
    """Fail closed when an executed batch has no successful postcondition evidence."""
    if not observations:
        return False, "No tool observation was produced"
    errors = [str(item.get("error") or "tool failed") for item in observations if item.get("status") != "ok"]
    if errors:
        return False, "; ".join(errors[:3])
    missing_data = [str(item.get("tool") or "tool") for item in observations if "data" not in item]
    if missing_data:
        return False, f"Missing postcondition data for: {', '.join(missing_data)}"
    return True, None


__all__ = [
    "LibraryItemState",
    "LibraryLifecycleEvent",
    "LibraryOperation",
    "LibraryOperationKind",
    "LibraryOperationStatus",
    "InvalidLibraryTransition",
    "advance_item_state",
    "verify_observations",
]
