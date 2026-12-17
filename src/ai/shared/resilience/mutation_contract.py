"""Canonical business contract for a completed write and its compensation."""

from __future__ import annotations

import uuid
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MutationOperation = Literal[
    "create",
    "update",
    "delete",
    "archive",
    "restore",
    "link",
    "unlink",
    "execute",
    "unknown",
]


class MutationContract(BaseModel):
    """Immutable descriptor shared by agents and the compensation engine."""

    model_config = ConfigDict(frozen=True)

    mutation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    agent: str = ""
    tool: str
    operation: MutationOperation = "unknown"
    entity_type: str
    entity_id: str
    space_id: str = ""
    trace_id: str = ""
    label: str = ""
    summary: str = ""
    before_state: dict[str, Any] | None = None
    after_state: dict[str, Any] | None = None
    resource_version: str | None = None
    idempotency_key: str = ""
    undo_method: Literal["DELETE", "PATCH", "PUT", "POST", "NONE"] = "DELETE"
    undo_path: str = ""
    undo_body: dict[str, Any] | None = None
    reversible: bool = True

    @model_validator(mode="after")
    def _normalize_contract(self) -> Self:
        if self.operation == "unknown":
            tool_name = self.tool.lower()
            inferred = "unknown"
            if any(token in tool_name for token in ("create", "add", "save", "upload")):
                inferred = "create"
            elif any(token in tool_name for token in ("update", "edit", "patch")):
                inferred = "update"
            elif any(token in tool_name for token in ("archive", "trash")):
                inferred = "archive"
            elif any(token in tool_name for token in ("delete", "remove", "clear")):
                inferred = "delete"
            elif any(token in tool_name for token in ("restore", "unarchive")):
                inferred = "restore"
            elif any(token in tool_name for token in ("link", "attach", "relate")):
                inferred = "link"
            elif any(token in tool_name for token in ("unlink", "detach")):
                inferred = "unlink"
            elif any(token in tool_name for token in ("run", "execute", "export", "sync")):
                inferred = "execute"
            object.__setattr__(self, "operation", inferred)
        if not self.idempotency_key.strip():
            object.__setattr__(self, "idempotency_key", f"mutation:{self.mutation_id}")
        if self.reversible and self.undo_method == "NONE":
            object.__setattr__(self, "reversible", False)
        if not self.summary.strip():
            object.__setattr__(
                self,
                "summary",
                self.label.strip() or f"{self.tool} ({self.entity_id})",
            )
        return self


__all__ = ["MutationContract", "MutationOperation"]
