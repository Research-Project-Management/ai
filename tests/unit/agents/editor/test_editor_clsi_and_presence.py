"""Unit tests for CLSI compile/word-count tools and live co-author presence conflict guard."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai.agents.editor.adapters.gateway.contracts import (
    EditorCompileDiagnostic,
    EditorCompileResult,
    EditorDocument,
    EditorFileInfo,
    EditorGatewayError,
    EditorPresenceUser,
    EditorScope,
    EditorWordCount,
)
from ai.agents.editor.adapters.gateway.http import HttpEditorGateway
from ai.agents.editor.capabilities.tools.clsi import (
    CompilePageArgs,
    WordCountArgs,
    handle_compile_page,
    handle_word_count,
)
from ai.agents.editor.capabilities.tools.contracts import EditorToolRuntime
from ai.agents.editor.capabilities.tools.patch import (
    ProposeEditArgs,
    handle_propose_edit,
)
from ai.agents.editor.capabilities.tools.registry import (
    build_default_editor_tool_registry,
)
from ai.agents.editor.domain.patching.validator import lint_latex_syntax


class _StubGateway:
    def __init__(
        self,
        *,
        compile_result: EditorCompileResult | None = None,
        word_count: EditorWordCount | None = None,
        presence: list[EditorPresenceUser] | None = None,
        presence_error: Exception | None = None,
    ) -> None:
        self._compile_result = compile_result or EditorCompileResult(success=True, status="success")
        self._word_count = word_count or EditorWordCount(total_words=1200, text_words=1050)
        self._presence = presence or []
        self._presence_error = presence_error
        self.compile_calls: list[dict[str, Any]] = []

    async def compile_page(self, scope: EditorScope, **kwargs: Any) -> EditorCompileResult:
        self.compile_calls.append({"scope": scope, **kwargs})
        return self._compile_result

    async def get_word_count(self, scope: EditorScope, **kwargs: Any) -> EditorWordCount:
        del scope, kwargs
        return self._word_count

    async def get_presence(self, scope: EditorScope) -> list[EditorPresenceUser]:
        del scope
        if self._presence_error is not None:
            raise self._presence_error
        return list(self._presence)

    async def list_files(
        self,
        scope: EditorScope,
        *,
        include_content: bool = False,
    ) -> list[EditorFileInfo]:
        del scope, include_content
        return []

    async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
        del scope
        return EditorDocument(id=doc_id, title="main.tex", content="")


def _make_runtime(gateway: Any, content: str = "") -> EditorToolRuntime:
    scope = EditorScope(
        space_id="space-1",
        page_id="page-1",
        active_file_id="file-main",
        active_file_path="main.tex",
    )
    runtime = EditorToolRuntime(gateway=gateway, scope=scope)
    if content:
        runtime.put_cached_file(
            file_id="file-main",
            file_path="main.tex",
            content=content,
        )
    return runtime


@pytest.mark.asyncio
async def test_http_editor_gateway_clsi_compile_word_count_and_presence() -> None:
    seen_requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        seen_requests.append((request.method, request.url.path, body))
        if request.url.path == "/api/v1/spaces/space-1/pages/compile":
            return httpx.Response(
                200,
                json={
                    "success": False,
                    "status": "failure",
                    "outcome": "compile_error",
                    "error": "Undefined control sequence",
                    "durationMs": 420,
                    "diagnosticsSummary": {"errorCount": 1, "warningCount": 1},
                    "diagnostics": [
                        {
                            "severity": "warning",
                            "file": "main.tex",
                            "line": 12,
                            "message": "Overfull hbox",
                        },
                        {
                            "severity": "error",
                            "file": "main.tex",
                            "line": 5,
                            "message": "Undefined control sequence \\mathbb",
                        },
                    ],
                    "logs": "! Undefined control sequence.\nl.5 $\\mathbb{R}$",
                },
            )
        if request.url.path == "/api/v1/spaces/space-1/pages/word-count":
            return httpx.Response(
                200,
                json={
                    "counts": {
                        "total": 850,
                        "words": 720,
                        "headers": 45,
                        "captions": 85,
                        "mathInline": 14,
                    }
                },
            )
        if request.url.path == "/api/v1/spaces/space-1/pages/docs/page-1/presence":
            return httpx.Response(
                200,
                json={
                    "activeUsers": [
                        {
                            "id": "u-2",
                            "userId": "u-2",
                            "name": "Minh",
                            "fileId": "file-main",
                            "cursor": {"line": 5, "column": 12},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        gw = HttpEditorGateway(
            base_url="http://backend.local",
            http_client=http,
            token_provider=lambda: "jwt-token",
        )
        scope = EditorScope(space_id="space-1", page_id="page-1")

        comp = await gw.compile_page(scope, main_file="main.tex", syntax_only=True)
        assert comp.success is False
        assert comp.error_count == 1
        assert comp.warning_count == 1
        # Errors must be sorted before warnings
        assert comp.diagnostics[0].severity == "error"
        assert comp.diagnostics[0].line == 5

        wc = await gw.get_word_count(scope, main_file="main.tex")
        assert wc.total_words == 850
        assert wc.text_words == 720
        assert wc.math_inline == 14

        users = await gw.get_presence(scope)
        assert len(users) == 1
        assert users[0].name == "Minh"
        assert users[0].line == 5

    assert seen_requests[0][0:2] == ("POST", "/api/v1/spaces/space-1/pages/compile")
    assert seen_requests[0][2] is not None and seen_requests[0][2]["syntaxOnly"] is True


@pytest.mark.asyncio
async def test_clsi_catches_real_compile_error_missed_by_static_lint() -> None:
    tex = (
        "\\documentclass{article}\n\\begin{document}\nLet $x \\in \\mathbb{R}$.\n\\end{document}\n"
    )
    # Static syntax lint alone reports 0 errors for missing amssymb package
    static_errors, _ = lint_latex_syntax(tex)
    assert static_errors == []

    # Real CLSI compile surfaces the exact missing-package error
    gw = _StubGateway(
        compile_result=EditorCompileResult(
            success=False,
            status="failure",
            error_count=1,
            diagnostics=(
                EditorCompileDiagnostic(
                    severity="error",
                    file="main.tex",
                    line=3,
                    message="Undefined control sequence \\mathbb",
                ),
            ),
        )
    )
    runtime = _make_runtime(gw, content=tex)
    res = await handle_compile_page(runtime, CompilePageArgs(syntax_only=True))
    assert res.status == "ok"
    assert res.data["success"] is False
    assert res.data["diagnostics"][0]["line"] == 3
    assert "\\mathbb" in res.data["diagnostics"][0]["message"]

    wc_res = await handle_word_count(runtime, WordCountArgs())
    assert wc_res.status == "ok"
    assert wc_res.data["total_words"] == 1200


@pytest.mark.asyncio
async def test_propose_edit_detects_live_coauthor_conflict_and_ignores_distant_or_error() -> None:
    tex = "\n".join(
        [
            "\\documentclass{article}",
            "\\begin{document}",
            "\\section{Intro}",
            "Line four text.",
            "Line five target.",
            "Line six text.",
            *[f"Filler line {i}." for i in range(7, 55)],
            "\\end{document}",
        ]
    )

    # 1. Co-author Minh actively editing line 5 -> MUST warn!
    gw_conflict = _StubGateway(
        presence=[
            EditorPresenceUser(id="u2", name="Minh", file_id="file-main", line=5, column=4),
            EditorPresenceUser(id="u3", name="Lan", file_id="file-main", line=50, column=1),
            EditorPresenceUser(id="u4", name="An", file_id="file-other", line=5, column=1),
        ]
    )
    rt1 = _make_runtime(gw_conflict, content=tex)
    res1 = await handle_propose_edit(
        rt1,
        ProposeEditArgs(
            search_text="Line four text.\nLine five target.",
            replace_text="Line four text.\nLine five revised.",
            title="Revise line 5",
        ),
    )
    assert res1.status == "ok"
    assert res1.patch is not None
    conflicts = res1.data.get("live_conflicts") or []
    assert len(conflicts) == 1
    assert "Minh" in conflicts[0]
    assert "live_coauthor_conflict" in res1.patch.warnings[-1]

    # 2. Presence backend down (503) -> fail-open, patch still succeeds cleanly
    gw_err = _StubGateway(presence_error=EditorGatewayError(503, "Realtime unavailable"))
    rt2 = _make_runtime(gw_err, content=tex)
    res2 = await handle_propose_edit(
        rt2,
        ProposeEditArgs(
            search_text="Line four text.\nLine five target.",
            replace_text="Line four text.\nLine five revised.",
            title="Revise line 5",
        ),
    )
    assert res2.status == "ok"
    assert "live_conflicts" not in res2.data


def test_default_editor_registry_exposes_clsi_read_tools() -> None:
    reg = build_default_editor_tool_registry()
    compile_spec = reg.get("compile_page")
    wc_spec = reg.get("get_word_count")
    assert compile_spec is not None and compile_spec.risk_tier == "read"
    assert wc_spec is not None and wc_spec.risk_tier == "read"
