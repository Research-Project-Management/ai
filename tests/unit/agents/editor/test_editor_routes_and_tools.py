"""Regression unit tests for Editor gateway routes, DTO projections, and local lint/validation."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai.agents.editor.adapters.gateway.authoring_mapping import project_citation_entries
from ai.agents.editor.adapters.gateway.contracts import EditorGatewayError, EditorScope
from ai.agents.editor.adapters.gateway.doc_mapping import extract_created_page_id
from ai.agents.editor.adapters.gateway.http import HttpEditorGateway
from ai.agents.editor.adapters.gateway.scope_routes import editor_page_route
from ai.agents.editor.capabilities.context.contracts import CompileErrorItem
from ai.agents.editor.capabilities.context.project_lint import lint_tex_files
from ai.agents.editor.capabilities.tools.analysis import (
    LintPagesArgs,
    handle_lint_latex,
    handle_validate_citations,
)
from ai.agents.editor.capabilities.tools.contracts import EditorToolRuntime
from ai.agents.editor.capabilities.tools.file_ops import EmptyArgs
from ai.agents.editor.capabilities.tools.pages import CreatePageArgs, handle_create_page
from ai.shared.resilience.mutations import MemoryJournal, bind_turn_journal


def test_project_citation_entries_joins_author_list_and_maps_source_file() -> None:
    raw = {
        "items": [
            {
                "key": "vaswani2017",
                "type": "inproceedings",
                "title": "Attention Is All You Need",
                "authors": ["Ashish Vaswani", "Noam Shazeer"],
                "year": "2017",
                "sourceFile": "/bib/references.bib",
            }
        ],
        "total": 1,
    }
    entries = project_citation_entries(raw, limit=50)
    assert len(entries) == 1
    assert entries[0].authors == "Ashish Vaswani, Noam Shazeer"
    assert entries[0].file_path == "bib/references.bib"
    assert entries[0].entry_type == "inproceedings"


@pytest.mark.asyncio
async def test_http_editor_gateway_canonical_backend_routes() -> None:
    seen: list[tuple[str, str, dict[str, str], Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8")) if req.content else None
        seen.append((req.method, req.url.path, dict(req.url.params), body))

        if req.url.path == "/api/v1/pages/spaces/space-1/citations" and req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "key": "dao2022",
                            "type": "article",
                            "title": "FlashAttention",
                            "authors": ["Tri Dao"],
                            "year": "2022",
                            "sourceFile": "refs.bib",
                        }
                    ],
                    "total": 1,
                },
            )
        if (
            req.url.path == "/api/v1/pages/spaces/space-1/citations/entries"
            and req.method == "POST"
        ):
            return httpx.Response(200, json={"entries": [{"key": "dao2022"}], "conflicts": []})
        if (
            req.url.path == "/api/v1/pages/spaces/space-1/citations/resolve"
            and req.method == "POST"
        ):
            return httpx.Response(200, json={"entries": [{"key": "vaswani2017"}], "conflicts": []})
        if (
            req.url.path == "/api/v1/pages/spaces/space-1/citations/sync-library"
            and req.method == "POST"
        ):
            return httpx.Response(200, json={"entries": [{"key": "lib1"}], "conflicts": []})
        if req.url.path == "/api/v1/pages/docs/doc-42/comments" and req.method == "GET":
            return httpx.Response(
                200,
                json={"comments": [{"id": "c1", "content": "Check eq 2", "status": "open"}]},
            )
        if req.url.path == "/api/v1/pages/docs/doc-42/suggestions" and req.method == "GET":
            return httpx.Response(
                200,
                json={"suggestions": [{"id": "s1", "type": "insert", "suggestedText": "x"}]},
            )
        if req.url.path == "/api/v1/pages/docs/doc-42/suggestions" and req.method == "POST":
            return httpx.Response(201, json={"suggestion": {"id": "s2"}})
        if req.url.path == "/api/v1/pages/spaces/space-1/docs" and req.method == "POST":
            return httpx.Response(
                201,
                json={
                    "page": {"id": "page-created-1", "title": (body or {})["title"]},
                    "rootPageId": "page-created-1",
                },
            )
        if (
            req.url.path
            in {
                "/api/v1/pages/spaces/space-1/search",
                "/api/v1/pages/spaces/personal/search",
            }
            and req.method == "POST"
        ):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "fileId": "doc-42",
                            "fileName": "main.tex",
                            "matches": [{"line": 3, "text": "\\cite{dao2022}", "matchStart": 5}],
                        }
                    ]
                },
            )
        if req.url.path == "/api/v1/pages/docs/page-1/files" and req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "files": [
                        {
                            "id": "doc-42",
                            "path": "main.tex",
                            "title": "main.tex",
                            "isRootDoc": True,
                            "content": (
                                "\\documentclass{article}\n"
                                "\\begin{document}\n"
                                "Cite \\cite{dao2022,missing2099}.\n"
                                "\\end{document}\n"
                            ),
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"message": f"404 {req.method} {req.url.path}"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpEditorGateway(
            base_url="http://backend.local",
            http_client=client,
            token_provider=lambda: "jwt-token",
        )
        assert not hasattr(gw, "validate_citations")
        assert not hasattr(gw, "lint_pages")

        scope = EditorScope(
            page_id="page-1",
            space_id="space-1",
            active_file_id="doc-42",
            active_file_path="main.tex",
        )

        # Missing space_id must fail fast
        with pytest.raises(EditorGatewayError, match="space_id"):
            await gw.list_citations(EditorScope(page_id="page-1", space_id=""))

        cites = await gw.list_citations(scope, query="flash", limit=10)
        assert len(cites) == 1
        assert cites[0].authors == "Tri Dao"
        assert cites[0].file_path == "refs.bib"

        await gw.add_bibtex_entries(
            scope, raw_bibtex="@article{dao2022,}", target_bib_file="refs.bib"
        )
        await gw.resolve_citation(scope, identifier="1706.03762")
        await gw.sync_library_citations(scope, collection_id="col-1")

        errors, _ = lint_tex_files(
            {
                "main.tex": (
                    "\\documentclass{article}\n\\begin{document}\n\\begin{itemize}\n\\end{document}"
                )
            },
            root_file_hint="main.tex",
        )
        assert len(errors) >= 1

        comments = await gw.list_review_comments(scope, status="open")
        assert len(comments) == 1
        suggestions = await gw.list_review_suggestions(scope, status="pending")
        assert len(suggestions) == 1
        await gw.create_review_suggestion(
            scope,
            doc_id="doc-42",
            change_type="insert",
            suggested_text="hi",
            from_line=1,
            from_column=0,
            to_line=1,
            to_column=0,
        )

        # create_page + undo journal verification
        args = CreatePageArgs.model_validate({"title": "Paper", "template_type": "article"})
        assert args.template_type == "example"

        journal = MemoryJournal()
        runtime = EditorToolRuntime(
            gateway=gw,
            scope=scope,
            compile_errors=(
                CompileErrorItem(
                    file="main.tex",
                    line=3,
                    severity="error",
                    message="Undefined control sequence",
                ),
            ),
        )
        with bind_turn_journal(journal, space_id="space-1", trace_id="trace-1"):
            create_res = await handle_create_page(runtime, args)

        assert create_res.status == "ok"
        assert extract_created_page_id(create_res.data) == "page-created-1"
        records = journal.list_mutations("space-1", "trace-1")
        assert len(records) == 1
        assert records[0].entity_id == "page-created-1"
        assert records[0].undo_method == "DELETE"
        assert records[0].undo_path == "/api/v1/pages/docs/page-created-1"
        assert editor_page_route("page-created-1") == "/api/v1/pages/docs/page-created-1"

        tool_val = await handle_validate_citations(runtime, EmptyArgs())
        assert tool_val.status == "ok"
        assert tool_val.data["valid"] is False
        assert "missing2099" in tool_val.data["undefinedKeys"]

        tool_lint = await handle_lint_latex(runtime, LintPagesArgs(whole_project=False))
        assert tool_lint.status == "ok"
        assert any("Undefined control sequence" in e["message"] for e in tool_lint.data["errors"])

    called_paths = [p for _, p, _, _ in seen]
    assert "/api/v1/pages/spaces/space-1/citations" in called_paths
    assert not any("/citations/search" in p for p in called_paths)
    assert not any("/citations/validate" in p for p in called_paths)
    assert not any("/diagnostics/" in p for p in called_paths)
    assert ("POST", "/api/v1/pages/spaces/space-1/docs") in [(m, p) for m, p, _, _ in seen]


@pytest.mark.asyncio
async def test_http_editor_gateway_get_symbols_requires_space_id() -> None:
    seen: list[tuple[str, str, dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, dict(req.url.params)))
        return httpx.Response(
            200, json={"labels": ["sec:intro"], "citations": [], "commands": [], "environments": []}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpEditorGateway(
            base_url="http://backend.local",
            http_client=client,
            token_provider=lambda: "jwt-token",
        )
        catalog = await gw.get_symbols(EditorScope(page_id="page-1", space_id="space-1"))
        assert catalog.labels == ("sec:intro",)

        with pytest.raises(EditorGatewayError, match="space_id"):
            await gw.get_symbols(EditorScope(page_id="page-1", space_id=""))

    assert seen == [
        ("GET", "/api/v1/pages/spaces/space-1/structure/symbols", {"pageId": "page-1"}),
    ]


@pytest.mark.asyncio
async def test_http_editor_gateway_search_pages_routes_space_and_personal_sentinel() -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen.append((req.method, req.url.path, body))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "fileId": "doc-1",
                        "fileName": "main.tex",
                        "matches": [{"line": 2, "text": "Intro", "matchStart": 0}],
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpEditorGateway(
            base_url="http://backend.local",
            http_client=client,
            token_provider=lambda: "jwt-token",
        )
        hits_space = await gw.search_pages(
            EditorScope(page_id="page-1", space_id="space-1"),
            query="Intro",
            file_ids=("doc-1",),
        )
        hits_personal = await gw.search_pages(
            EditorScope(page_id="page-99", space_id=""),
            query="Intro",
        )

    assert len(hits_space) == 1 and hits_space[0].line == 2
    assert len(hits_personal) == 1 and hits_personal[0].file_path == "main.tex"
    assert seen[0][0:2] == ("POST", "/api/v1/pages/spaces/space-1/search")
    assert seen[0][2]["pageId"] == "page-1"
    assert seen[0][2]["fileIds"] == ["doc-1"]
    assert seen[1][0:2] == ("POST", "/api/v1/pages/spaces/personal/search")
    assert seen[1][2]["pageId"] == "page-99"
