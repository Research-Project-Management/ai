"""Application contracts for Library operations and lifecycle events."""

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


class LibraryOperation(BaseModel):
    """Durable identity and outcome contract for one Library request."""

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(..., min_length=1)
    operation_id: str = Field(..., min_length=1)
    user_id: str = ""
    space_id: str = Field(..., min_length=1)
    space_type: Literal["personal", "project"]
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


__all__ = [
    "LibraryLifecycleEvent",
    "LibraryOperation",
    "LibraryOperationKind",
    "LibraryOperationStatus",
]
