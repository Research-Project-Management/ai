"""URL encoding and required-coordinate helpers for Flux Pages REST routes."""

from __future__ import annotations

from urllib.parse import quote

from ai.agents.editor.adapters.gateway.contracts import EditorGatewayError, EditorScope
from ai.shared.gateway.transport import encode_seg


def editor_page_route(space_id: str, page_id: str) -> str:
    """Return the scoped REST path for a single page/document resource."""
    return f"/api/v1/spaces/{encode_seg(space_id)}/pages/docs/{encode_seg(page_id)}"


def require_page_id(scope: EditorScope) -> str:
    """Require non-empty `scope.page_id`, raising `EditorGatewayError(400)` when absent."""
    clean = scope.page_id.strip()
    if not clean:
        raise EditorGatewayError(
            400,
            "Active page `page_id` is required to access page files",
        )
    return clean


def require_space_id(scope: EditorScope) -> str:
    """Require non-empty `scope.space_id`, raising `EditorGatewayError(400)` when absent."""
    clean = scope.space_id.strip()
    if not clean:
        raise EditorGatewayError(
            400,
            "Active `space_id` is required for this Pages operation",
        )
    return clean


def encoded_space_id(scope: EditorScope) -> str:
    """URL-encode required `scope.space_id`."""
    return quote(require_space_id(scope), safe="")


def encoded_page_id(scope: EditorScope) -> str:
    """URL-encode required `scope.page_id`."""
    return quote(require_page_id(scope), safe="")


def encoded_doc_id(scope: EditorScope, doc_id: str | None = None) -> str:
    """Resolve and URL-encode target document ID from explicit `doc_id`, active file, or page."""
    target = (doc_id or scope.active_file_id or require_page_id(scope)).strip()
    return quote(target, safe="")


__all__ = [
    "editor_page_route",
    "encoded_doc_id",
    "encoded_page_id",
    "encoded_space_id",
    "require_page_id",
    "require_space_id",
]
