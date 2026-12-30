"""Pages VFS, document, symbol catalog, search, creation, and presence REST client."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ai.agents.editor.adapters.gateway.contracts import (
    EditorDocument,
    EditorFileInfo,
    EditorGatewayError,
    EditorPresenceUser,
    EditorScope,
    EditorSearchHit,
    EditorSymbolCatalog,
)
from ai.agents.editor.adapters.gateway.doc_mapping import (
    extract_created_page_id,
    project_document,
    project_file_list,
    project_presence_users,
    project_search_hits,
    project_symbol_catalog,
)
from ai.agents.editor.adapters.gateway.scope_routes import (
    editor_page_route,
    encoded_page_id,
    encoded_space_id,
    require_page_id,
    require_space_id,
)
from ai.shared.gateway.transport import BackendTransport, encode_seg


def _normalize_template_type(template_type: str | None) -> Literal["blank", "example"] | None:
    if template_type is None:
        return None
    cleaned = template_type.strip().lower()
    if not cleaned:
        return None
    if cleaned == "blank":
        return "blank"
    if cleaned in {"example", "article"}:
        return "example"
    return "blank"


class EditorDocsClient:
    """Client handling scoped Pages VFS, search, and structure endpoints."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_files(
        self,
        scope: EditorScope,
        *,
        include_content: bool = False,
    ) -> list[EditorFileInfo]:
        page_id = encoded_page_id(scope)
        space_id = encoded_space_id(scope)
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{space_id}/pages/docs/{page_id}/files",
            params={"includeContent": "true" if include_content else "false"},
        )
        return project_file_list(raw, include_content=include_content)

    async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
        if not doc_id.strip():
            raise EditorGatewayError(400, "read_file requires a non-empty document ID")
        raw = await self._transport.request(
            "GET", editor_page_route(require_space_id(scope), doc_id)
        )
        if not isinstance(raw, dict):
            raise EditorGatewayError(502, "Unexpected document payload format from Backend")
        return project_document(raw, doc_id=doc_id)

    async def get_symbols(self, scope: EditorScope) -> EditorSymbolCatalog:
        raw_page_id = require_page_id(scope)
        space_id = encoded_space_id(scope)
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{space_id}/pages/structure/symbols",
            params={"pageId": raw_page_id},
        )
        return project_symbol_catalog(raw)

    async def search_pages(
        self,
        scope: EditorScope,
        *,
        query: str,
        case_sensitive: bool = False,
        whole_word: bool = False,
        use_regex: bool = False,
        file_ids: Sequence[str] = (),
        max_results: int = 30,
    ) -> list[EditorSearchHit]:
        clean_query = query.strip()
        if not clean_query:
            return []
        raw_page_id = require_page_id(scope)
        space_segment = encode_seg(require_space_id(scope))
        capped = max(1, min(max_results, 100))
        body: dict[str, Any] = {
            "pageId": raw_page_id,
            "query": clean_query,
            "caseSensitive": case_sensitive,
            "wholeWord": whole_word,
            "useRegex": use_regex,
            "maxResults": capped,
        }
        clean_ids = [str(fid).strip() for fid in file_ids if str(fid).strip()]
        if clean_ids:
            body["fileIds"] = clean_ids

        raw = await self._transport.request(
            "POST", f"/api/v1/spaces/{space_segment}/pages/search", json_body=body
        )
        return project_search_hits(raw, max_results=capped)

    async def create_page(
        self,
        scope: EditorScope,
        *,
        title: str,
        description: str | None = None,
        content: str | None = None,
        template_type: str | None = None,
    ) -> dict[str, Any]:
        space_id = encoded_space_id(scope)
        body: dict[str, Any] = {"title": title.strip() or "Untitled Page"}
        if description is not None and description.strip():
            body["description"] = description.strip()
        if content is not None and content.strip():
            body["content"] = content
        normalized_tpl = _normalize_template_type(template_type)
        if normalized_tpl is not None:
            body["templateType"] = normalized_tpl
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{space_id}/pages/docs",
            json_body=body,
        )
        if not isinstance(raw, dict):
            return {"result": raw}
        page_id = extract_created_page_id(raw)
        if page_id and "id" not in raw:
            nested_page = raw.get("page")
            nested_title = (
                nested_page.get("title")
                if isinstance(nested_page, dict) and nested_page.get("title")
                else body["title"]
            )
            return {**raw, "id": page_id, "title": raw.get("title") or nested_title}
        return raw

    async def get_presence(self, scope: EditorScope) -> list[EditorPresenceUser]:
        page_id = encoded_page_id(scope)
        space_id = encoded_space_id(scope)
        raw = await self._transport.request(
            "GET", f"/api/v1/spaces/{space_id}/pages/docs/{page_id}/presence"
        )
        return project_presence_users(raw)


__all__ = ["EditorDocsClient"]
