"""Safe non-destructive write Library tools (ingest paper, collections, tags/state, notes)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.library.gateway.client_base import (
    collection_bulk_detach_route,
    collection_items_route,
    collection_route,
    item_route,
    item_state_route,
    note_route,
)
from ai.agents.library.gateway.contracts import (
    ItemDetail,
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.gateway.mapping import clean_str_list
from ai.agents.library.tools.contracts import LibraryToolSpec, ToolResult
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_patch_undo,
    record_turn_mutation,
)


class AddPaperArgs(BaseModel):
    source: Literal["doi", "arxiv", "pmid", "isbn", "url"]
    identifier: str = ""
    url: str | None = None
    collection_id: str | None = None

    @model_validator(mode="after")
    def _require_identifier_or_url(self) -> Self:
        if not self.identifier.strip() and not (self.url or "").strip():
            raise ValueError("Either identifier or url must be provided")
        return self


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
        if (
            self.tags is None
            and self.read_status is None
            and self.is_starred is None
            and not self.link_item_ids
            and not (self.unlink_item_id or "").strip()
        ):
            raise ValueError("Provide at least one field to update on the item")
        return self


class SaveNoteArgs(BaseModel):
    content_md: str = Field(..., min_length=1)
    item_id: str | None = None
    note_id: str | None = None
    title: str | None = None
    tags: list[str] | None = None


class AddPapersArgs(BaseModel):
    items: list[AddPaperArgs] = Field(..., min_length=1, max_length=10)
    collection_id: str | None = None


_BATCH_CONCURRENCY = 3


def _dedupe_papers(items: list[AddPaperArgs]) -> list[AddPaperArgs]:
    unique: list[AddPaperArgs] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        effective = (item.identifier or item.url or "").strip().lower()
        key = (item.source, effective)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


async def _handle_add_papers(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: AddPapersArgs,
) -> ToolResult:
    unique_items = _dedupe_papers(args.items)
    sem = asyncio.Semaphore(_BATCH_CONCURRENCY)

    async def _ingest_one(item: AddPaperArgs) -> tuple[bool, dict[str, Any]]:
        async with sem:
            try:
                data = await gateway.write.add_paper(
                    scope,
                    source=item.source,
                    identifier=item.identifier,
                    url=item.url,
                    collection_id=item.collection_id or args.collection_id,
                )
                return True, data
            except (LibraryGatewayError, OSError, TimeoutError, ValueError) as exc:
                # Isolate per-item ingestion failures so remaining papers in the batch still succeed.
                return False, {
                    "source": item.source,
                    "identifier": item.identifier or item.url or "",
                    "error": str(exc),
                }

    results = await asyncio.gather(*(_ingest_one(item) for item in unique_items))
    added = [payload for ok, payload in results if ok]
    failed = [payload for ok, payload in results if not ok]
    status: Literal["ok", "error"] = "ok" if added or not failed else "error"
    return ToolResult(
        tool="add_papers",
        status=status,
        data={
            "total": len(unique_items),
            "added_count": len(added),
            "failed_count": len(failed),
            "added": added,
            "failed": failed,
        },
    )


async def _handle_add_paper(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: AddPaperArgs,
) -> ToolResult:
    data = await gateway.write.add_paper(
        scope,
        source=args.source,
        identifier=args.identifier,
        url=args.url,
        collection_id=args.collection_id,
    )
    return ToolResult(tool="add_paper", status="ok", data=data)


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
        col_id = _extract_id(data, "collection")
        if col_id:
            record_turn_mutation(
                MutationRecord(
                    tool="manage_collection",
                    entity_type="collection",
                    entity_id=col_id,
                    label=args.name or col_id,
                    undo_method="DELETE",
                    undo_path=collection_route(scope, col_id),
                )
            )
    elif args.collection_id and args.collection_id.strip() and args.item_ids:
        clean_col_id = args.collection_id.strip()
        clean_items = clean_str_list(args.item_ids)
        if clean_items and args.action == "assign":
            record_turn_mutation(
                MutationRecord(
                    tool="manage_collection",
                    entity_type="collection_items",
                    entity_id=f"{clean_col_id}:assign",
                    label=f"Assign {len(clean_items)} item(s)",
                    undo_method="POST",
                    undo_path=collection_bulk_detach_route(scope, clean_col_id),
                    undo_body={"itemIds": clean_items},
                )
            )
        elif clean_items and args.action == "detach":
            record_turn_mutation(
                MutationRecord(
                    tool="manage_collection",
                    entity_type="collection_items",
                    entity_id=f"{clean_col_id}:detach",
                    label=f"Detach {len(clean_items)} item(s)",
                    undo_method="POST",
                    undo_path=collection_items_route(scope, clean_col_id),
                    undo_body={"itemIds": clean_items},
                )
            )
    return ToolResult(tool="manage_collection", status="ok", data=data)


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
    except (LibraryGatewayError, KeyError, TimeoutError, OSError):
        return None


async def _handle_organize_item(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: OrganizeItemArgs,
) -> ToolResult:
    existing: ItemDetail | None = None
    needs_existing = (args.tags is not None and not args.replace_tags) or is_turn_journal_bound()
    if needs_existing:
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
        if existing is not None and not args.replace_tags and incoming:
            merged = list(existing.tags)
            seen_lower = {t.lower() for t in merged}
            for tag in incoming:
                if tag.lower() not in seen_lower:
                    seen_lower.add(tag.lower())
                    merged.append(tag)
            effective_tags = merged
        else:
            effective_tags = incoming

    data = await gateway.write.organize_item(
        scope,
        item_id=args.item_id,
        tags=effective_tags,
        read_status=args.read_status,
        is_starred=args.is_starred,
        link_item_ids=args.link_item_ids,
        unlink_item_id=args.unlink_item_id,
    )

    if existing is not None:
        clean_item_id = args.item_id.strip()
        if args.tags is not None:
            record_patch_undo(
                tool="organize_item",
                entity_type="library_item",
                entity_id=clean_item_id,
                label=existing.title or args.item_id,
                path=item_route(scope, clean_item_id),
                before_state={"tags": list(existing.tags)},
                method="PATCH",
            )
        if args.read_status is not None and existing.read_status:
            record_patch_undo(
                tool="organize_item",
                entity_type="library_item_state",
                entity_id=clean_item_id,
                label=existing.title or args.item_id,
                path=item_state_route(scope, clean_item_id),
                before_state={"readStatus": existing.read_status},
                method="PATCH",
            )

    return ToolResult(tool="organize_item", status="ok", data=data)


async def _handle_save_note(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: SaveNoteArgs,
) -> ToolResult:
    data = await gateway.write.save_note(
        scope,
        note_id=args.note_id,
        item_id=args.item_id,
        title=args.title,
        content_md=args.content_md,
        tags=args.tags,
    )
    if not (args.note_id and args.note_id.strip()):
        note_id = _extract_id(data, "note")
        if note_id:
            record_turn_mutation(
                MutationRecord(
                    tool="save_note",
                    entity_type="note",
                    entity_id=note_id,
                    label=args.title or "Note",
                    undo_method="DELETE",
                    undo_path=note_route(scope, note_id),
                )
            )
    return ToolResult(tool="save_note", status="ok", data=data)


def build_write_tools() -> tuple[LibraryToolSpec, ...]:
    """Return non-destructive safe_write Library tools."""
    return (
        LibraryToolSpec(
            name="add_paper",
            description="Ingest a paper into the Flux Library from a DOI, arXiv ID, PMID, ISBN, or URL (optionally into collection_id).",
            args_schema=AddPaperArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_add_paper,
        ),
        LibraryToolSpec(
            name="add_papers",
            description="Batch-ingest 1 to 10 papers into the Flux Library (deduplicated, partial-failure safe, single HITL approval).",
            args_schema=AddPapersArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_add_papers,
        ),
        LibraryToolSpec(
            name="manage_collection",
            description="Create or rename a library collection, or assign/move/detach item_ids in a collection.",
            args_schema=ManageCollectionArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_manage_collection,
        ),
        LibraryToolSpec(
            name="organize_item",
            description="Update an item's tags, reading status (unread/reading/completed), starred state, or link/unlink related items.",
            args_schema=OrganizeItemArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_organize_item,
        ),
        LibraryToolSpec(
            name="save_note",
            description="Create or update a Markdown literature note in the library (optionally attached to item_id).",
            args_schema=SaveNoteArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_save_note,
        ),
    )
