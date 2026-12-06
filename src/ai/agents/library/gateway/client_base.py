"""Route selection helper for Library REST clients."""

from __future__ import annotations

from typing import Final, assert_never
from urllib.parse import quote

from ai.agents.library.gateway.contracts import LibraryScope

_PERSONAL_SENTINELS: Final[frozenset[str]] = frozenset({"personal", "me", "user"})


def _is_personal_scope(scope: LibraryScope) -> bool:
    match scope.scope_type:
        case "personal":
            return True
        case "project":
            if not scope.space_id.strip():
                raise ValueError("Project scope requires a non-empty space_id")
            return False
        case "auto":
            space = scope.space_id.strip()
            if not space or space.lower() in _PERSONAL_SENTINELS:
                return True
            user_id = scope.user_id.strip()
            return bool(user_id and space == user_id)
        case _:
            assert_never(scope.scope_type)


def library_route(scope: LibraryScope, suffix: str) -> str:
    """Build personal (`spaces/user`) or space-scoped Library API path."""
    clean_suffix = suffix.lstrip("/")
    if _is_personal_scope(scope):
        return f"/api/v1/spaces/user/library/{clean_suffix}"
    encoded_space = quote(scope.space_id.strip(), safe="")
    return f"/api/v1/spaces/{encoded_space}/library/{clean_suffix}"


def _encode_id(entity_id: str) -> str:
    return quote(entity_id.strip(), safe="")


def collection_route(scope: LibraryScope, collection_id: str) -> str:
    """Build the REST path for a specific library collection."""
    return library_route(scope, f"collections/{_encode_id(collection_id)}")


def collection_items_route(scope: LibraryScope, collection_id: str) -> str:
    """Build the REST path for assigning items to a library collection."""
    return library_route(scope, f"collections/{_encode_id(collection_id)}/items")


def collection_bulk_detach_route(scope: LibraryScope, collection_id: str) -> str:
    """Build the REST path for detaching items from a library collection."""
    return library_route(scope, f"collections/{_encode_id(collection_id)}/items/bulk-detach")


def collection_move_items_route(scope: LibraryScope, collection_id: str) -> str:
    """Build the REST path for moving items into a library collection."""
    return library_route(scope, f"collections/{_encode_id(collection_id)}/move-items")


def item_route(scope: LibraryScope, item_id: str) -> str:
    """Build the REST path for a specific library item."""
    return library_route(scope, f"items/{_encode_id(item_id)}")


def item_relations_route(scope: LibraryScope, item_id: str) -> str:
    """Build the REST path for a library item's relations."""
    return library_route(scope, f"items/{_encode_id(item_id)}/relations")


def attachment_annotations_route(scope: LibraryScope, attachment_id: str) -> str:
    """Build the REST path for a library attachment's annotations."""
    return library_route(scope, f"attachments/{_encode_id(attachment_id)}/annotations")


def item_state_route(scope: LibraryScope, item_id: str) -> str:
    """Build the REST path for a library item's reading/starred state."""
    return library_route(scope, f"items/{_encode_id(item_id)}/state")


def note_route(scope: LibraryScope, note_id: str) -> str:
    """Build the REST path for a specific library note."""
    return library_route(scope, f"notes/{_encode_id(note_id)}")
