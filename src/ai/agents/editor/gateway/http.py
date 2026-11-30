"""HTTP adapter implementing EditorGateway against NestJS Flux Pages APIs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal
from urllib.parse import quote

import httpx

from ai.agents.editor.context.citation_audit import audit_citation_gaps
from ai.agents.editor.context.latex_scanner import is_tex_or_sty_path
from ai.agents.editor.context.structure_audit import audit_page_structure
from ai.agents.editor.gateway.contracts import (
    EditorCitationEntry,
    EditorCompileResult,
    EditorDocument,
    EditorFileInfo,
    EditorGatewayError,
    EditorPresenceUser,
    EditorReviewComment,
    EditorReviewSuggestion,
    EditorScope,
    EditorSearchHit,
    EditorSymbolCatalog,
    EditorWordCount,
)
from ai.agents.editor.gateway.mapping import (
    extract_created_page_id,
    project_citation_entries,
    project_compile_result,
    project_document,
    project_file_list,
    project_presence_users,
    project_review_comments,
    project_review_suggestions,
    project_search_hits,
    project_symbol_catalog,
    project_word_count,
)
from ai.agents.editor.patching.validator import lint_latex_syntax
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.gateway.transport import BackendTransport, encode_seg


def editor_page_route(page_id: str) -> str:
    """Return the REST path for a single page/document resource."""
    return f"/api/v1/pages/docs/{encode_seg(page_id)}"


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


class HttpEditorGateway:
    """Async REST adapter calling Flux Backend `/api/v1/pages/...` APIs with JWT delegation."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
        token_provider: Callable[[], str] = get_delegation_token,
        internal_api_key: str = "",
    ) -> None:
        self._transport = BackendTransport(
            base_url=base_url,
            service="Pages",
            error_factory=EditorGatewayError,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            token_provider=token_provider,
            internal_api_key=internal_api_key,
        )

    def _require_page_id(self, scope: EditorScope) -> str:
        clean = scope.page_id.strip()
        if not clean:
            raise EditorGatewayError(
                400,
                "Active page `page_id` is required to access page files",
            )
        return clean

    def _require_space_id(self, scope: EditorScope) -> str:
        clean = scope.space_id.strip()
        if not clean:
            raise EditorGatewayError(
                400,
                "Active `space_id` is required for this Pages operation",
            )
        return clean

    def _encoded_space_id(self, scope: EditorScope) -> str:
        return quote(self._require_space_id(scope), safe="")

    def _encoded_page_id(self, scope: EditorScope) -> str:
        return quote(self._require_page_id(scope), safe="")

    def _encoded_doc_id(self, scope: EditorScope, doc_id: str | None = None) -> str:
        target = (doc_id or scope.active_file_id or self._require_page_id(scope)).strip()
        return quote(target, safe="")

    async def list_files(
        self,
        scope: EditorScope,
        *,
        include_content: bool = False,
    ) -> list[EditorFileInfo]:
        page_id = self._encoded_page_id(scope)
        raw = await self._transport.request(
            "GET",
            f"/api/v1/pages/docs/{page_id}/files",
            params={"includeContent": "true" if include_content else "false"},
        )
        return project_file_list(raw, include_content=include_content)

    async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
        del scope
        if not doc_id.strip():
            raise EditorGatewayError(400, "read_file requires a non-empty document ID")
        raw = await self._transport.request("GET", editor_page_route(doc_id))
        if not isinstance(raw, dict):
            raise EditorGatewayError(502, "Unexpected document payload format from Backend")
        return project_document(raw, doc_id=doc_id)

    async def get_symbols(self, scope: EditorScope) -> EditorSymbolCatalog:
        raw_page_id = self._require_page_id(scope)
        if scope.space_id.strip():
            space_id = self._encoded_space_id(scope)
            raw = await self._transport.request(
                "GET",
                f"/api/v1/pages/spaces/{space_id}/structure/symbols",
                params={"pageId": raw_page_id},
            )
        else:
            page_id = quote(raw_page_id, safe="")
            raw = await self._transport.request(
                "GET", f"/api/v1/pages/pages/{page_id}/structure/symbols"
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
        page_id = self._encoded_page_id(scope)
        capped = max(1, min(max_results, 100))
        body: dict[str, Any] = {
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
            "POST", f"/api/v1/pages/pages/{page_id}/search", json_body=body
        )
        return project_search_hits(raw, max_results=capped)

    async def list_citations(
        self,
        scope: EditorScope,
        *,
        query: str = "",
        limit: int = 100,
    ) -> list[EditorCitationEntry]:
        encoded_space = self._encoded_space_id(scope)
        capped = max(1, min(limit, 500))
        params: dict[str, Any] = {"limit": capped}
        if scope.page_id.strip():
            params["pageId"] = scope.page_id.strip()
        clean_query = query.strip()
        if clean_query:
            params["query"] = clean_query
        raw = await self._transport.request(
            "GET",
            f"/api/v1/pages/spaces/{encoded_space}/citations",
            params=params,
        )
        return project_citation_entries(raw, limit=capped)

    async def validate_citations(self, scope: EditorScope) -> dict[str, Any]:
        entries = await self.list_citations(scope, limit=500)
        seen_lower: dict[str, str] = {}
        duplicate_keys: list[str] = []
        missing_metadata: list[dict[str, Any]] = []
        known_keys: set[str] = set()

        for entry in entries:
            known_keys.add(entry.key)
            low = entry.key.lower()
            if low in seen_lower and entry.key not in duplicate_keys:
                duplicate_keys.append(entry.key)
            else:
                seen_lower[low] = entry.key

            missing_fields: list[str] = []
            if not entry.title.strip():
                missing_fields.append("title")
            if not entry.authors.strip():
                missing_fields.append("authors")
            if not entry.year.strip():
                missing_fields.append("year")
            if missing_fields:
                missing_metadata.append({"key": entry.key, "missing": missing_fields})

        undefined_keys: set[str] = set()
        used_lower: set[str] = set()
        if scope.page_id.strip():
            try:
                files = await self.list_files(scope, include_content=True)
            except EditorGatewayError:
                files = []
            for f in files:
                if f.content and is_tex_or_sty_path(f.path, is_root=f.is_root):
                    if f.path.lower().endswith(".sty"):
                        continue
                    gap = audit_citation_gaps(
                        f.content,
                        file_path=f.path,
                        known_bib_keys=frozenset(known_keys),
                    )
                    undefined_keys.update(gap.undefined_keys)
                    unused_set = {u.lower() for u in gap.unused_bib_keys}
                    for k in known_keys:
                        if k.lower() not in unused_set:
                            used_lower.add(k.lower())

        unused_keys = (
            sorted(k for k in known_keys if k.lower() not in used_lower)
            if scope.page_id.strip()
            else []
        )
        return {
            "valid": not duplicate_keys and not undefined_keys,
            "totalEntries": len(entries),
            "duplicateKeys": duplicate_keys,
            "missingMetadata": missing_metadata,
            "undefinedKeys": sorted(undefined_keys),
            "unusedKeys": unused_keys,
        }

    async def lint_pages(
        self,
        scope: EditorScope,
        *,
        content: str | None = None,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        tex_files: dict[str, str] = {}
        root_hint: str | None = None
        if content is not None:
            filename = (
                file_path or scope.active_file_path or "main.tex"
            ).lstrip("/") or "main.tex"
            tex_files[filename] = content
            root_hint = filename
        elif scope.page_id.strip():
            files = await self.list_files(scope, include_content=True)
            for f in files:
                clean_path = f.path.lstrip("/") or f.title or "main.tex"
                if f.content is not None and is_tex_or_sty_path(clean_path, is_root=f.is_root):
                    tex_files[clean_path] = f.content
                    if f.is_root:
                        root_hint = clean_path

        errors: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        for path, text in tex_files.items():
            if path.lower().endswith(".sty"):
                continue
            f_errs, f_warns = lint_latex_syntax(text, file_path=path)
            errors.extend(f_errs)
            warnings.extend(f_warns)

        if tex_files:
            struct = audit_page_structure(
                tex_files,
                root_file_hint=root_hint or scope.active_file_path,
            )
            for dup in struct.duplicate_labels:
                warnings.append(
                    {
                        "file": root_hint or "main.tex",
                        "line": None,
                        "severity": "warning",
                        "message": f"Duplicate label `{dup.label}` at {', '.join(dup.locations)}",
                    }
                )
            for uref in struct.undefined_refs:
                warnings.append(
                    {
                        "file": uref.file_path,
                        "line": uref.line,
                        "severity": "warning",
                        "message": f"Undefined reference `{uref.command}{{{uref.key}}}`",
                    }
                )
            for minc in struct.missing_includes:
                errors.append(
                    {
                        "file": minc.file_path,
                        "line": minc.line,
                        "severity": "error",
                        "message": f"Missing included file `{minc.target}`",
                    }
                )
            for mpkg in struct.missing_packages:
                warnings.append(
                    {
                        "file": mpkg.file_path,
                        "line": mpkg.line,
                        "severity": "warning",
                        "message": f"Missing `\\usepackage{{{mpkg.package}}}` for {mpkg.trigger}",
                    }
                )

        return {"errors": errors, "warnings": warnings}

    async def list_review_comments(
        self,
        scope: EditorScope,
        *,
        doc_id: str | None = None,
        status: str | None = None,
    ) -> list[EditorReviewComment]:
        encoded_id = self._encoded_doc_id(scope, doc_id)
        params: dict[str, Any] = {}
        if status and status.strip().lower() in {"open", "resolved"}:
            params["status"] = status.strip().lower()

        raw = await self._transport.request(
            "GET",
            f"/api/v1/pages/docs/{encoded_id}/comments",
            params=params or None,
        )
        return project_review_comments(raw)

    async def list_review_suggestions(
        self,
        scope: EditorScope,
        *,
        doc_id: str | None = None,
        status: str | None = None,
    ) -> list[EditorReviewSuggestion]:
        encoded_id = self._encoded_doc_id(scope, doc_id)
        params: dict[str, Any] = {}
        if status and status.strip().lower() in {"pending", "accepted", "rejected"}:
            params["status"] = status.strip().lower()

        raw = await self._transport.request(
            "GET",
            f"/api/v1/pages/docs/{encoded_id}/suggestions",
            params=params or None,
        )
        return project_review_suggestions(raw)

    async def add_bibtex_entries(
        self,
        scope: EditorScope,
        *,
        raw_bibtex: str | None = None,
        entries: Sequence[dict[str, Any]] = (),
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        encoded_space = self._encoded_space_id(scope)
        body: dict[str, Any] = {
            "targetBibFile": target_bib_file.strip() or "references.bib",
        }
        if scope.page_id.strip():
            body["pageId"] = scope.page_id.strip()
        if raw_bibtex and raw_bibtex.strip():
            body["rawBibtex"] = raw_bibtex.strip()
        if entries:
            body["entries"] = list(entries)
        raw = await self._transport.request(
            "POST",
            f"/api/v1/pages/spaces/{encoded_space}/citations/entries",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def resolve_citation(
        self,
        scope: EditorScope,
        *,
        identifier: str,
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        encoded_space = self._encoded_space_id(scope)
        body: dict[str, Any] = {
            "identifier": identifier.strip(),
            "targetBibFile": target_bib_file.strip() or "references.bib",
        }
        if scope.page_id.strip():
            body["pageId"] = scope.page_id.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/pages/spaces/{encoded_space}/citations/resolve",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def sync_library_citations(
        self,
        scope: EditorScope,
        *,
        collection_id: str,
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        encoded_space = self._encoded_space_id(scope)
        body: dict[str, Any] = {
            "collectionId": collection_id.strip(),
            "targetBibFile": target_bib_file.strip() or "references.bib",
        }
        if scope.page_id.strip():
            body["pageId"] = scope.page_id.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/pages/spaces/{encoded_space}/citations/sync-library",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def create_review_suggestion(
        self,
        scope: EditorScope,
        *,
        doc_id: str,
        change_type: Literal["insert", "delete"],
        suggested_text: str = "",
        original_text: str = "",
        from_line: int,
        from_column: int,
        to_line: int,
        to_column: int,
    ) -> dict[str, Any]:
        encoded_id = self._encoded_doc_id(scope, doc_id)
        body: dict[str, Any] = {
            "type": change_type,
            "suggestedText": suggested_text,
            "originalText": original_text,
            "fromLine": from_line,
            "fromColumn": from_column,
            "toLine": to_line,
            "toColumn": to_column,
        }
        if scope.space_id.strip():
            body["spaceId"] = scope.space_id.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/pages/docs/{encoded_id}/suggestions",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def create_page(
        self,
        scope: EditorScope,
        *,
        title: str,
        description: str | None = None,
        content: str | None = None,
        template_type: str | None = None,
    ) -> dict[str, Any]:
        space_id = self._encoded_space_id(scope)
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
            f"/api/v1/pages/spaces/{space_id}/docs",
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

    async def compile_page(
        self,
        scope: EditorScope,
        *,
        main_file: str | None = None,
        source: str | None = None,
        syntax_only: bool = True,
        draft: bool = False,
        engine: Literal["pdflatex", "xelatex", "lualatex", "latex"] | None = None,
        timeout_ms: int | None = None,
    ) -> EditorCompileResult:
        body: dict[str, Any] = {"syntaxOnly": syntax_only, "draft": draft}
        if scope.space_id.strip():
            body["spaceId"] = scope.space_id.strip()
        if scope.page_id.strip():
            body["pageId"] = scope.page_id.strip()
        if main_file and main_file.strip():
            body["mainFile"] = main_file.strip().lstrip("/")
        if source is not None:
            body["source"] = source
        if engine is not None:
            body["engine"] = engine
        if timeout_ms is not None:
            body["timeoutMs"] = max(5000, min(timeout_ms, 120_000))
        raw = await self._transport.request("POST", "/api/v1/pages/clsi/compile", json_body=body)
        return project_compile_result(raw)

    async def get_word_count(
        self,
        scope: EditorScope,
        *,
        main_file: str | None = None,
    ) -> EditorWordCount:
        body: dict[str, Any] = {}
        if scope.space_id.strip():
            body["spaceId"] = scope.space_id.strip()
        if scope.page_id.strip():
            body["pageId"] = scope.page_id.strip()
        if main_file and main_file.strip():
            body["mainFile"] = main_file.strip().lstrip("/")
        raw = await self._transport.request("POST", "/api/v1/pages/clsi/word-count", json_body=body)
        return project_word_count(raw)

    async def get_presence(self, scope: EditorScope) -> list[EditorPresenceUser]:
        page_id = self._encoded_page_id(scope)
        raw = await self._transport.request("GET", f"/api/v1/pages/docs/{page_id}/presence")
        return project_presence_users(raw)
