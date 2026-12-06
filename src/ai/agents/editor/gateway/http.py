"""Composed HTTP adapter implementing EditorGateway against NestJS Flux Pages & Experiments APIs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import httpx

from ai.agents.editor.gateway.authoring_client import EditorAuthoringClient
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
from ai.agents.editor.gateway.docs_client import EditorDocsClient
from ai.agents.editor.gateway.github_client import EditorGitHubSyncClient
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.gateway.transport import BackendTransport
from ai.shared.resilience.circuit_breaker import CircuitBreaker


class HttpEditorGateway:
    """Async REST adapter composing focused docs, authoring/CLSI/runs, and GitHub sync clients."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
        token_provider: Callable[[], str] = get_delegation_token,
        internal_api_key: str = "",
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._transport = BackendTransport(
            base_url=base_url,
            service="Pages",
            error_factory=EditorGatewayError,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            token_provider=token_provider,
            internal_api_key=internal_api_key,
            circuit_breaker=circuit_breaker,
        )
        self._docs = EditorDocsClient(self._transport)
        self._authoring = EditorAuthoringClient(self._transport)
        self._github = EditorGitHubSyncClient(self._transport)

    async def list_files(
        self,
        scope: EditorScope,
        *,
        include_content: bool = False,
    ) -> list[EditorFileInfo]:
        return await self._docs.list_files(scope, include_content=include_content)

    async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
        return await self._docs.read_file(scope, doc_id)

    async def get_symbols(self, scope: EditorScope) -> EditorSymbolCatalog:
        return await self._docs.get_symbols(scope)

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
        return await self._docs.search_pages(
            scope,
            query=query,
            case_sensitive=case_sensitive,
            whole_word=whole_word,
            use_regex=use_regex,
            file_ids=file_ids,
            max_results=max_results,
        )

    async def create_page(
        self,
        scope: EditorScope,
        *,
        title: str,
        description: str | None = None,
        content: str | None = None,
        template_type: str | None = None,
    ) -> dict[str, Any]:
        return await self._docs.create_page(
            scope,
            title=title,
            description=description,
            content=content,
            template_type=template_type,
        )

    async def get_presence(self, scope: EditorScope) -> list[EditorPresenceUser]:
        return await self._docs.get_presence(scope)

    async def list_citations(
        self,
        scope: EditorScope,
        *,
        query: str = "",
        limit: int = 100,
    ) -> list[EditorCitationEntry]:
        return await self._authoring.list_citations(scope, query=query, limit=limit)

    async def add_bibtex_entries(
        self,
        scope: EditorScope,
        *,
        raw_bibtex: str | None = None,
        entries: Sequence[dict[str, Any]] = (),
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        return await self._authoring.add_bibtex_entries(
            scope,
            raw_bibtex=raw_bibtex,
            entries=entries,
            target_bib_file=target_bib_file,
        )

    async def resolve_citation(
        self,
        scope: EditorScope,
        *,
        identifier: str,
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        return await self._authoring.resolve_citation(
            scope,
            identifier=identifier,
            target_bib_file=target_bib_file,
        )

    async def sync_library_citations(
        self,
        scope: EditorScope,
        *,
        collection_id: str,
        target_bib_file: str = "references.bib",
    ) -> dict[str, Any]:
        return await self._authoring.sync_library_citations(
            scope,
            collection_id=collection_id,
            target_bib_file=target_bib_file,
        )

    async def list_review_comments(
        self,
        scope: EditorScope,
        *,
        doc_id: str | None = None,
        status: str | None = None,
    ) -> list[EditorReviewComment]:
        return await self._authoring.list_review_comments(scope, doc_id=doc_id, status=status)

    async def list_review_suggestions(
        self,
        scope: EditorScope,
        *,
        doc_id: str | None = None,
        status: str | None = None,
    ) -> list[EditorReviewSuggestion]:
        return await self._authoring.list_review_suggestions(scope, doc_id=doc_id, status=status)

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
        return await self._authoring.create_review_suggestion(
            scope,
            doc_id=doc_id,
            change_type=change_type,
            suggested_text=suggested_text,
            original_text=original_text,
            from_line=from_line,
            from_column=from_column,
            to_line=to_line,
            to_column=to_column,
        )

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
        return await self._authoring.compile_page(
            scope,
            main_file=main_file,
            source=source,
            syntax_only=syntax_only,
            draft=draft,
            engine=engine,
            timeout_ms=timeout_ms,
        )

    async def get_word_count(
        self,
        scope: EditorScope,
        *,
        main_file: str | None = None,
    ) -> EditorWordCount:
        return await self._authoring.get_word_count(scope, main_file=main_file)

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
        return await self._authoring.export_experiment_runs_latex(
            scope,
            run_ids=run_ids,
            metric_keys=metric_keys,
            style=style,
            caption=caption,
            label=label,
            highlight_best=highlight_best,
        )

    async def get_github_link(self, scope: EditorScope) -> dict[str, Any]:
        return await self._github.get_github_link(scope)

    async def list_github_files(
        self,
        scope: EditorScope,
        *,
        branch: str | None = None,
    ) -> dict[str, Any]:
        return await self._github.list_github_files(scope, branch=branch)

    async def read_github_file(
        self,
        scope: EditorScope,
        *,
        path: str,
        ref: str | None = None,
    ) -> dict[str, Any]:
        return await self._github.read_github_file(scope, path=path, ref=ref)

    async def push_to_github(
        self,
        scope: EditorScope,
        *,
        commit_message: str,
        branch: str | None = None,
    ) -> dict[str, Any]:
        return await self._github.push_to_github(scope, commit_message=commit_message, branch=branch)


__all__ = ["HttpEditorGateway"]
