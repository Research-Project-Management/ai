"""Collection management tool (`manage_collection`) for `library_agent`."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.library.adapters.gateway.contracts import LibraryGateway, LibraryScope
from ai.agents.library.adapters.gateway.journal import (
    record_collection_created_undo,
    record_collection_membership_undo,
)
from ai.agents.library.capabilities.tools.contracts import LibraryToolSpec, ToolResult


class ManageCollectionArgs(BaseModel):
    action: Literal["create", "rename", "assign", "move", "detach"]
    collection_id: str | None = None
    name: str | None = None
    parent_id: str | None = None
    item_ids: list[str] = Field(default_factory=list)
    source_collection_id: str | None = None

    @model_validator(mode="after")
    def _validate_action_requirements(self) -> Self:
        if self.action == "create" and not (self.name or "").strip():
            raise ValueError("name is required when action='create'")
        if self.action == "rename" and (
            not (self.collection_id or "").strip() or not (self.name or "").strip()
        ):
            raise ValueError("collection_id and name are required when action='rename'")
        if self.action in ("assign", "move", "detach") and (
            not (self.collection_id or "").strip() or not self.item_ids
        ):
            raise ValueError(f"collection_id and item_ids are required when action={self.action!r}")
        return self


def _extract_id(data: dict[str, Any], *nested_keys: str) -> str:
    raw_id = data.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    for key in nested_keys:
        nested = data.get(key)
        if isinstance(nested, dict):
            sub_id = nested.get("id")
            if isinstance(sub_id, str) and sub_id.strip():
                return sub_id.strip()
    return ""


async def _handle_manage_collection(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: ManageCollectionArgs,
) -> ToolResult:
    data = await gateway.write.manage_collection(
        scope,
        action=args.action,
        collection_id=args.collection_id,
        name=args.name,
        parent_id=args.parent_id,
        item_ids=args.item_ids,
        source_collection_id=args.source_collection_id,
    )
    if args.action == "create":
        record_collection_created_undo(
            scope,
            collection_id=_extract_id(data, "collection"),
            name=args.name,
        )
    elif (
        args.collection_id
        and args.collection_id.strip()
        and args.item_ids
        and args.action in ("assign", "detach")
    ):
        record_collection_membership_undo(
            scope,
            action=args.action,
            collection_id=args.collection_id,
            item_ids=args.item_ids,
        )
    return ToolResult(tool="manage_collection", status="ok", data=data)


def build_collection_tools() -> tuple[LibraryToolSpec, ...]:
    """Build safe_write collection management tools."""
    return (
        LibraryToolSpec(
            name="manage_collection",
            description="Create or rename a library collection, or assign/move/detach item_ids in a collection.",
            args_schema=ManageCollectionArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_manage_collection,
        ),
    )
