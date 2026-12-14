"""Gateway-layer mutation journaling for Library write operations.

Keeps Backend REST paths, HTTP verbs, and camelCase JSON undo payloads inside
`gateway/` so the tool layer (`tools/write.py`) remains HTTP-agnostic.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ai.agents.library.adapters.gateway.client_base import (
    collection_bulk_detach_route,
    collection_items_route,
    collection_route,
    item_route,
    item_state_route,
    note_route,
)
from ai.agents.library.adapters.gateway.contracts import ItemDetail, LibraryScope
from ai.agents.library.adapters.gateway.mapping import clean_str_list
from ai.shared.resilience.mutations import (
    MutationRecord,
    record_patch_undo,
    record_turn_mutation,
)


def record_collection_created_undo(
    scope: LibraryScope,
    *,
    collection_id: str,
    name: str | None,
) -> None:
    """Record undo descriptor for a newly created collection."""
    clean_id = collection_id.strip()
    if not clean_id:
        return
    record_turn_mutation(
        MutationRecord(
            tool="manage_collection",
            entity_type="collection",
            entity_id=clean_id,
            label=name or clean_id,
            undo_method="DELETE",
            undo_path=collection_route(scope, clean_id),
        )
    )


def record_collection_membership_undo(
    scope: LibraryScope,
    *,
    action: Literal["assign", "detach"],
    collection_id: str,
    item_ids: Sequence[str],
) -> None:
    """Record undo descriptor for assigning or detaching items in a collection."""
    clean_col_id = collection_id.strip()
    clean_items = clean_str_list(item_ids)
    if not clean_col_id or not clean_items:
        return
    if action == "assign":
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
    else:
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


def record_organize_item_undo(
    scope: LibraryScope,
    *,
    item_id: str,
    existing: ItemDetail,
    tags_updated: bool,
    read_status_updated: bool,
) -> None:
    """Record PATCH undo descriptors for tag/read_status updates on an item."""
    clean_item_id = item_id.strip()
    if not clean_item_id:
        return
    if tags_updated:
        record_patch_undo(
            tool="organize_item",
            entity_type="library_item",
            entity_id=clean_item_id,
            label=existing.title or item_id,
            path=item_route(scope, clean_item_id),
            before_state={"tags": list(existing.tags)},
            method="PATCH",
        )
    if read_status_updated and existing.read_status:
        record_patch_undo(
            tool="organize_item",
            entity_type="library_item_state",
            entity_id=clean_item_id,
            label=existing.title or item_id,
            path=item_state_route(scope, clean_item_id),
            before_state={"readStatus": existing.read_status},
            method="PATCH",
        )


def record_note_created_undo(
    scope: LibraryScope,
    *,
    note_id: str,
    title: str | None,
) -> None:
    """Record DELETE undo descriptor for a newly created literature note."""
    clean_id = note_id.strip()
    if not clean_id:
        return
    record_turn_mutation(
        MutationRecord(
            tool="save_note",
            entity_type="note",
            entity_id=clean_id,
            label=title or "Note",
            undo_method="DELETE",
            undo_path=note_route(scope, clean_id),
        )
    )
