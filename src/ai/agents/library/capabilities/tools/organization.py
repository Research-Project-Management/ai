"""Item organization tool (`organize_item`) for `library_agent`."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.library.adapters.gateway.contracts import (
    ItemDetail,
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.adapters.gateway.journal import record_organize_item_undo
from ai.agents.library.adapters.gateway.mapping import clean_str_list
from ai.agents.library.capabilities.tools.contracts import LibraryToolSpec, ToolResult
from ai.shared.resilience.mutations import is_turn_journal_bound


class OrganizeItemArgs(BaseModel):
    item_id: str = Field(..., min_length=1)
    tags: list[str] | None = None
    replace_tags: bool = Field(
        default=False,
        description="Set true only to replace all existing tags instead of merging with existing tags.",
    )
    read_status: Literal["unread", "reading", "read", "completed"] | None = None
    is_starred: bool | None = None
    link_item_ids: list[str] = Field(default_factory=list)
    unlink_item_id: str | None = None

    @model_validator(mode="after")
    def _require_at_least_one_update(self) -> Self:
        has_effective_tags = self.tags is not None and (
            self.replace_tags or bool(clean_str_list(self.tags))
        )
        if (
            not has_effective_tags
            and self.read_status is None
            and self.is_starred is None
            and not self.link_item_ids
            and not (self.unlink_item_id or "").strip()
        ):
            raise ValueError("Provide at least one field to update on the item")
        return self


async def _safe_get_existing_item(
    gateway: LibraryGateway,
    scope: LibraryScope,
    item_id: str,
) -> ItemDetail | None:
    try:
        return await gateway.read.get_item(
            scope,
            item_id,
            include_notes=False,
            include_relations=False,
            include_annotations=False,
        )
    except (LibraryGatewayError, TimeoutError, OSError):
        # Caller handles None explicitly (rejects tag merge or skips undo snapshot).
        return None


async def _handle_organize_item(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: OrganizeItemArgs,
) -> ToolResult:
    existing: ItemDetail | None = None
    needs_tag_merge = args.tags is not None and not args.replace_tags
    needs_undo_snapshot = is_turn_journal_bound() and (
        args.tags is not None or args.read_status is not None
    )
    if needs_tag_merge or needs_undo_snapshot:
        existing = await _safe_get_existing_item(gateway, scope, args.item_id)

    effective_tags: list[str] | None = args.tags
    if args.tags is not None:
        incoming = clean_str_list(args.tags)
        if not args.replace_tags and existing is None:
            return ToolResult(
                tool="organize_item",
                status="error",
                error="Could not load existing item tags to merge safely; retry or pass replace_tags=true explicitly.",
            )
        if existing is not None and not args.replace_tags:
            if not incoming:
                effective_tags = None
            else:
                merged = list(existing.tags)
                seen_lower = {t.lower() for t in merged}
                for tag in incoming:
                    if tag.lower() not in seen_lower:
                        seen_lower.add(tag.lower())
                        merged.append(tag)
                effective_tags = merged
        else:
            effective_tags = incoming

    max_cas_attempts = 3 if needs_tag_merge else 1
    data: dict[str, Any] = {}
    for attempt in range(1, max_cas_attempts + 1):
        if attempt > 1:
            existing = await _safe_get_existing_item(gateway, scope, args.item_id)
            if existing is None:
                return ToolResult(
                    tool="organize_item",
                    status="error",
                    error="Version conflict while merging tags and failed to reload latest item.",
                )
            if args.tags is not None and not args.replace_tags:
                incoming = clean_str_list(args.tags)
                merged = list(existing.tags)
                seen_lower = {t.lower() for t in merged}
                for tag in incoming:
                    if tag.lower() not in seen_lower:
                        seen_lower.add(tag.lower())
                        merged.append(tag)
                effective_tags = merged

        try:
            data = await gateway.write.organize_item(
                scope,
                item_id=args.item_id,
                tags=effective_tags,
                read_status=args.read_status,
                is_starred=args.is_starred,
                link_item_ids=args.link_item_ids,
                unlink_item_id=args.unlink_item_id,
                expected_version=existing.version if existing is not None else None,
            )
            break
        except LibraryGatewayError as exc:
            if exc.status_code in (409, 412) and attempt < max_cas_attempts:
                continue
            raise

    if existing is not None:
        record_organize_item_undo(
            scope,
            item_id=args.item_id,
            existing=existing,
            tags_updated=args.tags is not None,
            read_status_updated=args.read_status is not None,
        )

    return ToolResult(tool="organize_item", status="ok", data=data)


def build_organization_tools() -> tuple[LibraryToolSpec, ...]:
    """Build safe_write item organization tools."""
    return (
        LibraryToolSpec(
            name="organize_item",
            description="Update an item's tags, reading status (unread/reading/completed), starred state, or link/unlink related items.",
            args_schema=OrganizeItemArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_organize_item,
        ),
    )
