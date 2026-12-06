"""Citations, collaborator review threads, CLSI compile/word-count, and Experiment Runs client."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ai.agents.editor.gateway.authoring_mapping import (
    project_citation_entries,
    project_compile_result,
    project_review_comments,
    project_review_suggestions,
    project_word_count,
)
from ai.agents.editor.gateway.contracts import (
    EditorCitationEntry,
    EditorCompileResult,
    EditorGatewayError,
    EditorReviewComment,
    EditorReviewSuggestion,
    EditorScope,
    EditorWordCount,
)
from ai.agents.editor.gateway.scope_routes import encoded_doc_id, encoded_space_id
from ai.shared.gateway.transport import BackendTransport


class EditorAuthoringClient:
    """Client handling citations, review comments/suggestions, CLSI, and experiment-run export."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_citations(
        self,
        scope: EditorScope,
        *,
        query: str = "",
        limit: int = 100,
    ) -> list[EditorCitationEntry]:
        encoded_space = encoded_space_id(scope)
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

    async def _post_space_citation(
        self,
        scope: EditorScope,
        suffix: str,
        body: dict[str, Any],
        target_bib_file: str,
    ) -> dict[str, Any]:
        encoded_space = encoded_space_id(scope)
        payload: dict[str, Any] = {
            **body,
            "targetBibFile": target_bib_file.strip() or "references.bib",
        }
        if scope.page_id.strip():
            payload["pageId"] = scope.page_id.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/pages/spaces/{encoded_space}/citations/{suffix}",
            json_body=payload,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def add_bibtex_entries(
        self,
        scope: EditorScope,
        *,
        raw_bibtex: str | None = None,
        entries: Sequence[dict[str, Any]] = (),
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if raw_bibtex and raw_bibtex.strip():
            body["rawBibtex"] = raw_bibtex.strip()
        if entries:
            body["entries"] = list(entries)
        return await self._post_space_citation(scope, "entries", body, target_bib_file)

    async def resolve_citation(
        self,
        scope: EditorScope,
        *,
        identifier: str,
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        return await self._post_space_citation(
            scope,
            "resolve",
            {"identifier": identifier.strip()},
            target_bib_file,
        )

    async def sync_library_citations(
        self,
        scope: EditorScope,
        *,
        collection_id: str,
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        return await self._post_space_citation(
            scope,
            "sync-library",
            {"collectionId": collection_id.strip()},
            target_bib_file,
        )

    async def list_review_comments(
        self,
        scope: EditorScope,
        *,
        doc_id: str | None = None,
        status: str | None = None,
    ) -> list[EditorReviewComment]:
        encoded_id = encoded_doc_id(scope, doc_id)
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
        encoded_id = encoded_doc_id(scope, doc_id)
        params: dict[str, Any] = {}
        if status and status.strip().lower() in {"pending", "accepted", "rejected"}:
            params["status"] = status.strip().lower()

        raw = await self._transport.request(
            "GET",
            f"/api/v1/pages/docs/{encoded_id}/suggestions",
            params=params or None,
        )
        return project_review_suggestions(raw)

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
        encoded_id = encoded_doc_id(scope, doc_id)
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

    async def export_experiment_runs_latex(
        self,
        scope: EditorScope,
        *,
        run_ids: Sequence[str],
        metric_keys: Sequence[str] = (),
        style: Literal["booktabs", "ieee", "plain"] = "booktabs",
        caption: str = "Experimental Results",
        label: str = "tab:results",
        highlight_best: bool = True,
    ) -> dict[str, Any]:
        encoded_space = encoded_space_id(scope)
        clean_run_ids = [r.strip() for r in run_ids if r.strip()]
        if not clean_run_ids:
            raise EditorGatewayError(
                400, "export_experiment_runs_latex requires at least one run_id"
            )
        clean_keys = [k.strip() for k in metric_keys if k.strip()]
        if not clean_keys:
            try:
                cmp_raw = await self._transport.request(
                    "POST",
                    f"/api/v1/spaces/{encoded_space}/experiment-runs/compare",
                    json_body={"runIds": clean_run_ids},
                )
                if isinstance(cmp_raw, dict) and isinstance(cmp_raw.get("metricKeys"), list):
                    clean_keys = [str(k).strip() for k in cmp_raw["metricKeys"] if str(k).strip()]
            except EditorGatewayError:
                # Optional metric-key discovery probe; proceed with export-latex directly if absent.
                clean_keys = []

        body: dict[str, Any] = {
            "runIds": clean_run_ids,
            "metricKeys": clean_keys,
            "style": style,
            "caption": caption,
            "label": label,
            "highlightBest": highlight_best,
        }
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{encoded_space}/experiment-runs/export-latex",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"latex": str(raw)}


__all__ = ["EditorAuthoringClient"]
