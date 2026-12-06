"""Unit tests for Editor overhaul: synthesizer observations, 60-file concurrency, lint, and E2P."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import httpx
import pytest

from ai.agents.editor.context.project_lint import lint_tex_files
from ai.agents.editor.gateway.contracts import (
    EditorCitationEntry,
    EditorDocument,
    EditorFileInfo,
    EditorGateway,
    EditorGatewayError,
    EditorScope,
)
from ai.agents.editor.gateway.http import HttpEditorGateway
from ai.agents.editor.github.contracts import GitHubArtifactContent, GitHubArtifactGateway
from ai.agents.editor.tools.analysis import (
    LintPagesArgs,
    ScanCitationGapsArgs,
    handle_lint_latex,
    handle_scan_citation_gaps,
    handle_validate_citations,
)
from ai.agents.editor.tools.contracts import EditorToolRuntime
from ai.agents.editor.tools.file_ops import EmptyArgs
from ai.agents.editor.tools.project_sources import collect_project_tex_files
from ai.agents.editor.tools.table import (
    InsertExperimentTableArgs,
    build_table_tools,
    handle_insert_experiment_table,
)
from ai.agents.editor.workflow.prompts import format_observations_block


def test_synthesizer_preserves_diagnostics_and_patch_warnings_while_stripping_bulky_reads() -> None:
    observations = [
        {"tool": "read_file", "status": "ok", "data": {"content": "L001: bulky raw tex dump"}},
        {"tool": "propose_edit", "status": "ok", "data": {"patch_id": "clean-patch-1", "warnings": []}},
        {
            "tool": "propose_edit",
            "status": "ok",
            "data": {
                "patch_id": "warn-patch-2",
                "file_path": "sections/method.tex",
                "warnings": ["Citation key(s) not verified in project .bib files: smith2099."],
                "live_conflicts": ["live_coauthor_conflict: Minh editing L12"],
            },
        },
        {"tool": "insert_experiment_table", "status": "ok", "data": {"table_latex": "\\toprule", "warnings": []}},
        {"tool": "get_word_count", "status": "ok", "data": {"total_words": 4321}},
        {"tool": "compile_page", "status": "ok", "data": {"success": True, "warning_count": 2}},
        {"tool": "lint_pages", "status": "ok", "data": {"errors": [], "warnings": []}},
        {"tool": "validate_citations", "status": "ok", "data": {"valid": True, "totalEntries": 12}},
        {"tool": "scan_citation_gaps", "status": "ok", "data": {"total_citations_used": 9}},
        {"tool": "get_github_status", "status": "ok", "data": {"isConnected": True}},
        {"tool": "list_github_files", "status": "ok", "data": {"files": ["eval/results.csv"]}},
    ]
    rendered = format_observations_block(
        query="Fix intro, check word count, and compile",
        context_snapshot_text="",
        observations=observations,
        patches=[{"id": "clean-patch-1", "file_path": "main.tex", "title": "Fix intro"}],
        for_synthesis=True,
    )
    assert "bulky raw tex dump" not in rendered
    assert "clean-patch-1" not in rendered
    assert "warn-patch-2" not in rendered
    assert "\\toprule" not in rendered
    # Preserved diagnostic tools & patch warnings
    assert "4321" in rendered
    assert "compile_page" in rendered
    assert "lint_pages" in rendered
    assert "validate_citations" in rendered
    assert "scan_citation_gaps" in rendered
    assert "get_github_status" in rendered
    assert "list_github_files" in rendered
    assert "smith2099" in rendered
    assert "live_coauthor_conflict" in rendered


@pytest.mark.asyncio
async def test_collect_project_tex_files_60_cap_semaphore_8_and_bib_error_handling() -> None:
    class _ManyFilesGateway:
        def __init__(self, *, fail_bib: bool = False) -> None:
            self.fail_bib = fail_bib
            self.in_flight = 0
            self.peak_in_flight = 0

        async def list_files(
            self, scope: EditorScope, *, include_content: bool = False
        ) -> list[EditorFileInfo]:
            del scope, include_content
            return [
                EditorFileInfo(id=f"f-{i}", path=f"sections/s{i:02d}.tex", is_root=(i == 0))
                for i in range(65)
            ]

        async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
            del scope
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.005)
                idx = int(doc_id.split("-")[1])
                return EditorDocument(
                    id=doc_id,
                    path=f"sections/s{idx:02d}.tex",
                    content=f"\\section{{Sec {idx}}}\nCite \\cite{{vaswani2017}}.\n",
                )
            finally:
                self.in_flight -= 1

        async def list_citations(
            self, scope: EditorScope, *, query: str = "", limit: int = 100
        ) -> list[EditorCitationEntry]:
            del scope, query, limit
            if self.fail_bib:
                raise EditorGatewayError(503, "BibTeX service temporarily unavailable")
            return [
                EditorCitationEntry(
                    key="vaswani2017", title="Attention", authors="Vaswani", year="2017"
                ),
                EditorCitationEntry(
                    key="dao2022", title="FlashAttention", authors="Dao", year="2022"
                ),
                EditorCitationEntry(
                    key="orphan2020", title="Unused Paper", authors="Smith", year="2020"
                ),
            ]

    gw_ok = _ManyFilesGateway(fail_bib=False)
    rt_ok = EditorToolRuntime(
        gateway=cast(EditorGateway, gw_ok),
        scope=EditorScope(page_id="p-1", space_id="sp-1", active_file_path="sections/s00.tex"),
    )
    tex_files, root_path, skipped = await collect_project_tex_files(rt_ok)
    assert len(tex_files) == 60
    assert root_path == "sections/s00.tex"
    assert len(skipped) == 5
    assert 2 <= gw_ok.peak_in_flight <= 8

    # Bib fetch failure MUST NOT falsely claim \cite{vaswani2017} is undefined!
    gw_err = _ManyFilesGateway(fail_bib=True)
    rt_err = EditorToolRuntime(
        gateway=cast(EditorGateway, gw_err),
        scope=EditorScope(page_id="p-1", space_id="sp-1", active_file_path="sections/s00.tex"),
    )
    rt_err.put_cached_file(
        file_id="f-0",
        file_path="sections/s00.tex",
        content="\\section{Intro}\nSee \\cite{vaswani2017}.\n",
    )
    val_err = await handle_validate_citations(rt_err, EmptyArgs())
    assert val_err.status == "error"
    assert "bib_fetch_error" in val_err.data

    lint_res = await handle_lint_latex(rt_err, LintPagesArgs(whole_project=False))
    assert lint_res.status == "ok"
    assert "bib_fetch_error" in lint_res.data
    assert not any("Undefined citation key" in w["message"] for w in lint_res.data["warnings"])


@pytest.mark.asyncio
async def test_scan_citation_gaps_single_file_vs_whole_project_unused_bib_keys() -> None:
    class _MultiTexGateway:
        async def list_files(
            self, scope: EditorScope, *, include_content: bool = False
        ) -> list[EditorFileInfo]:
            del scope, include_content
            return [
                EditorFileInfo(
                    id="d-intro",
                    path="sections/intro.tex",
                    is_root=True,
                    content="\\begin{document}\n\\section{Intro}\nWe cite \\cite{vaswani2017}.\n\\end{document}\n",
                ),
                EditorFileInfo(
                    id="d-rel",
                    path="sections/related.tex",
                    content="\\section{Related}\nSee also \\cite{dao2022}.\n",
                ),
            ]

        async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
            del scope
            return EditorDocument(
                id=doc_id,
                path="sections/intro.tex",
                content="\\begin{document}\n\\section{Intro}\nWe cite \\cite{vaswani2017}.\n\\end{document}\n",
            )

        async def list_citations(
            self, scope: EditorScope, *, query: str = "", limit: int = 100
        ) -> list[EditorCitationEntry]:
            del scope, query, limit
            return [
                EditorCitationEntry(key="vaswani2017", title="A", authors="V", year="2017"),
                EditorCitationEntry(key="dao2022", title="B", authors="D", year="2022"),
                EditorCitationEntry(key="truly_unused", title="C", authors="X", year="2021"),
            ]

    rt = EditorToolRuntime(
        gateway=cast(EditorGateway, _MultiTexGateway()),
        scope=EditorScope(page_id="p-1", space_id="sp-1", active_file_path="sections/intro.tex"),
    )
    single = await handle_scan_citation_gaps(
        rt, ScanCitationGapsArgs(file_path="sections/intro.tex", whole_project=False)
    )
    assert single.status == "ok"
    # dao2022 is cited in related.tex -> single-file scan must NOT falsely report unused_bib_keys
    assert single.data["unused_bib_keys"] == []

    whole = await handle_scan_citation_gaps(rt, ScanCitationGapsArgs(whole_project=True))
    assert whole.status == "ok"
    assert whole.data["unused_bib_keys"] == ["truly_unused"]


def test_project_lint_separates_cite_and_ref_keys_matches_tokens_and_parses_dup_location() -> None:
    # >5 undefined cites in main.tex so lint_latex_syntax caps its warning list at the first 5
    # (`a1, a2, a3, a4, a5_transformer2023`), leaving `project` and `transformer` for audit_citation_gaps!
    tex_files = {
        "main.tex": (
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\input{sections/sub}\n"
            "\\cite{a1,a2,a3,a4,a5_transformer2023,project,transformer}\n"
            "See \\ref{a1}.\n"
            "\\end{document}\n"
        ),
        "sections/sub.tex": (
            "\\section{Sub}\\label{sec:dup}\n"
            "\\subsection{Again}\\label{sec:dup}\n"
        ),
    }
    _, warnings = lint_tex_files(
        tex_files,
        root_file_hint="main.tex",
        known_cite_keys=frozenset({"vaswani2017"}),
        known_labels=frozenset(),
    )
    messages = [w["message"] for w in warnings]
    # 1) Same identifier `a1` used in \cite{a1} AND \ref{a1} -> \ref{a1} warning MUST NOT be suppressed!
    assert any("Undefined reference `\\ref{a1}`" in m for m in messages)
    # 2) `transformer` and `project` are NOT suppressed by `a5_transformer2023` or English prose `project`!
    assert any("Undefined citation key `\\cite{transformer}`" in m for m in messages)
    assert any("Undefined citation key `\\cite{project}`" in m for m in messages)
    # 3) Duplicate label populates exact file and line from `dup.locations[0]`
    dup_warns = [w for w in warnings if "Duplicate label `sec:dup`" in w["message"]]
    assert len(dup_warns) == 1
    assert dup_warns[0]["file"] == "sections/sub.tex"
    assert dup_warns[0]["line"] == 1


@pytest.mark.asyncio
async def test_insert_experiment_table_runs_export_page_vfs_and_multi_seed_pooling() -> None:
    specs = build_table_tools()
    assert specs[0].idempotent is False

    tex_doc = "\\documentclass{article}\n\\begin{document}\n\\section{Results}\nText.\n\\end{document}\n"
    seen_routes: list[tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8")) if req.content else None
        seen_routes.append((req.method, req.url.path, body))
        if req.url.path == "/api/v1/spaces/sp-1/experiment-runs/compare":
            return httpx.Response(200, json={"metricKeys": ["acc", "loss"]})
        if req.url.path == "/api/v1/spaces/sp-1/experiment-runs/export-latex":
            return httpx.Response(
                200,
                json={
                    "latex": (
                        "\\begin{table}[t]\n\\centering\n\\caption{Run Results}\n"
                        "\\label{tab:runs}\n\\begin{tabular}{lrr}\n\\toprule\n"
                        "Run & acc & loss \\\\\n\\midrule\n"
                        "Flux-v2 & \\textbf{0.9620} & \\textbf{0.1100} \\\\\n"
                        "\\bottomrule\n\\end{tabular}\n\\end{table}"
                    ),
                    "runCount": 2,
                },
            )
        if req.url.path == "/api/v1/integrations/github/pages/p-1":
            return httpx.Response(200, json={"isConnected": False, "link": None})
        if req.url.path == "/api/v1/pages/docs/p-1/files":
            return httpx.Response(
                200,
                json={
                    "files": [
                        {"id": "d-main", "path": "main.tex", "isRootDoc": True},
                        {"id": "d-csv", "path": "data/ablation.csv", "isRootDoc": False},
                    ]
                },
            )
        if req.url.path == "/api/v1/pages/docs/d-csv":
            return httpx.Response(
                200,
                json={
                    "id": "d-csv",
                    "path": "data/ablation.csv",
                    "content": "Method,Acc\nBaseline,84.0\nOurs,91.5\n",
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpEditorGateway(
            base_url="http://backend.local",
            http_client=client,
            token_provider=lambda: "jwt",
        )
        # 1. Backend `experiment-runs/export-latex` via `run_ids`
        rt_runs = EditorToolRuntime(
            gateway=gw,
            scope=EditorScope(page_id="p-1", space_id="sp-1", active_file_path="main.tex"),
        )
        rt_runs.put_cached_file(file_id="d-main", file_path="main.tex", content=tex_doc)
        res_runs = await handle_insert_experiment_table(
            rt_runs,
            InsertExperimentTableArgs(
                run_ids=["run-uuid-1", "run-uuid-2"],
                label="tab:runs",
                target_section="Results",
            ),
        )
        assert res_runs.status == "ok"
        assert res_runs.patch is not None
        assert "0.9620" in res_runs.patch.replace_text
        assert res_runs.data["run_ids"] == ["run-uuid-1", "run-uuid-2"]
        assert ("POST", "/api/v1/spaces/sp-1/experiment-runs/export-latex") in [
            (m, p) for m, p, _ in seen_routes
        ]

        # 2. Pages VFS CSV fallback when no GitHub repo is linked
        rt_vfs = EditorToolRuntime(
            gateway=gw,
            scope=EditorScope(page_id="p-1", space_id="sp-1", active_file_path="main.tex"),
        )
        rt_vfs.put_cached_file(file_id="d-main", file_path="main.tex", content=tex_doc)
        res_vfs = await handle_insert_experiment_table(
            rt_vfs,
            InsertExperimentTableArgs(
                file_path="data/ablation.csv",
                label="tab:vfs",
                target_section="Results",
            ),
        )
        assert res_vfs.status == "ok"
        assert "\\textbf{91.50}" in res_vfs.data["table_latex"]
        assert res_vfs.data["source"]["type"] == "page_vfs"

    # 3. Multi-seed GitHub CSV pooling via `file_paths`
    class _MultiSeedGh:
        async def fetch_artifact(
            self,
            *,
            repo: str,
            path: str,
            ref: str = "main",
            auth_token: str | None = None,
        ) -> GitHubArtifactContent:
            del auth_token
            seed_val = {"eval/s1.csv": "88.0", "eval/s2.csv": "90.0"}[path]
            return GitHubArtifactContent(
                repo=repo,
                path=path,
                ref=ref,
                commit_sha="1234567890abcdef1234567890abcdef12345678",
                content=f"Method,Acc\nOurs,{seed_val}\nBaseline,80.0\n",
                format="csv",
                url=f"https://github.com/{repo}/blob/main/{path}",
            )

    rt_pool = EditorToolRuntime(
        gateway=gw,
        scope=EditorScope(page_id="p-1", space_id="sp-1", active_file_path="main.tex"),
    )
    rt_pool.put_cached_file(file_id="d-main", file_path="main.tex", content=tex_doc)
    res_pool = await handle_insert_experiment_table(
        rt_pool,
        InsertExperimentTableArgs(
            repo="org/exp",
            file_paths=["eval/s1.csv", "eval/s2.csv"],
            label="tab:pooled",
            target_section="Results",
            precision=2,
        ),
        artifact_client=cast(GitHubArtifactGateway, _MultiSeedGh()),
    )
    assert res_pool.status == "ok"
    assert "89.00 $\\pm$" in res_pool.data["table_latex"]
    assert len(res_pool.data["artifacts"]) == 2
