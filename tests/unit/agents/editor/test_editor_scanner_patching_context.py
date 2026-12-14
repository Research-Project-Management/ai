"""Regression unit tests for Editor LaTeX scanner, patching, context, GitHub client, and table."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

import httpx
import pytest

from ai.agents.editor.adapters.gateway.contracts import EditorDocument, EditorFileInfo, EditorScope
from ai.agents.editor.adapters.github.client import HttpGitHubArtifactClient
from ai.agents.editor.adapters.github.contracts import GitHubArtifactContent, GitHubArtifactError
from ai.agents.editor.capabilities.context.builder import (
    build_editor_context_snapshot,
    format_context_for_prompt,
)
from ai.agents.editor.capabilities.context.citation_audit import audit_citation_gaps
from ai.agents.editor.capabilities.context.latex_scanner import mask_environments
from ai.agents.editor.capabilities.context.preamble import extract_preamble_summary
from ai.agents.editor.capabilities.context.structure_audit import audit_page_structure
from ai.agents.editor.capabilities.patching.matcher import check_patch_overlap, resolve_patch
from ai.agents.editor.capabilities.patching.validator import validate_patched_latex
from ai.agents.editor.capabilities.tabular.builder import _escape_latex_text
from ai.agents.editor.capabilities.tools.contracts import EditorToolRuntime
from ai.agents.editor.capabilities.tools.table import (
    InsertResultsTableArgs,
    _find_section_anchor,
    handle_insert_results_table,
)
from ai.agents.editor.workflow.prompts import build_synthesizer_prompt, format_observations_block
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.resilience.contracts import CircuitBreakerConfig, CircuitState


def test_mask_environments_ignores_inner_envs_and_masks_verbatim_boundaries() -> None:
    tex = (
        "Before \\begin{lstlisting} { \\cite{fake1} \\begin{itemize}\n"
        "inner \\end{verbatim} % \\begin{align}\n"
        "unclosed { \\end{lstlisting} After % trailing comment\n"
        "\\begin{Verbatim} inline { \\end{Verbatim}\n"
    )
    masked = mask_environments(tex, strip_inline_verb=True)
    assert masked == [
        "Before \\begin{lstlisting}",
        "",
        "\\end{lstlisting} After ",
        "\\begin{Verbatim}\\end{Verbatim}",
    ]
    val = validate_patched_latex("", tex)
    assert val.ok is True


def test_escape_latex_text_and_commented_section_anchor() -> None:
    escaped = _escape_latex_text("Cost ($100) ~5ms 10^3 and 89.0 $\\pm$ 1.2")
    assert "\\$100" in escaped
    assert "\\textasciitilde{}5ms" in escaped
    assert "10\\textasciicircum{}3" in escaped
    assert "$\\pm$" in escaped

    doc = "% \\section{Experiments}\n\\section{Real Experiments}\nBody\n"
    assert _find_section_anchor(doc, "Experiments") == "\\section{Real Experiments}"


@pytest.mark.asyncio
async def test_insert_results_table_does_not_mutate_file_cache() -> None:
    original_tex = (
        "\\documentclass{article}\n\\begin{document}\n\\section{Results}\nText.\n\\end{document}\n"
    )

    class _StubGw:
        async def list_files(
            self, scope: EditorScope, *, include_content: bool = False
        ) -> list[EditorFileInfo]:
            del scope, include_content
            return [EditorFileInfo(id="d1", path="main.tex", title="main.tex", is_root=True)]

        async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
            del scope, doc_id
            return EditorDocument(id="d1", path="main.tex", title="main.tex", content=original_tex)

    class _StubArtifactClient:
        async def fetch_artifact(
            self, *, repo: str, path: str, ref: str = "main", auth_token: str | None = None
        ) -> GitHubArtifactContent:
            del auth_token
            return GitHubArtifactContent(
                repo=repo,
                path=path,
                ref=ref,
                commit_sha="abcdef1234567890abcdef1234567890abcdef12",
                content="Model,Acc\nOurs,95.2\nBaseline,90.1\n",
                format="csv",
                size_bytes=32,
                url="https://github.com/org/repo/blob/abcdef1/results.csv",
            )

    runtime = EditorToolRuntime(
        gateway=_StubGw(),  # type: ignore[arg-type]
        scope=EditorScope(page_id="p1", space_id="s1", active_file_path="main.tex"),
    )
    runtime.put_cached_file(file_id="d1", file_path="main.tex", content=original_tex)

    res = await handle_insert_results_table(
        runtime,
        InsertResultsTableArgs(
            repo="my_org/my_repo", file_path="results.csv", target_section="Results"
        ),
        artifact_client=_StubArtifactClient(),  # type: ignore[arg-type]
    )
    assert res.status == "ok"
    assert len(runtime.patches) == 1
    assert "my\\_org/my\\_repo" in res.data["table_latex"]
    cached = runtime.get_cached_file(file_path="main.tex")
    assert cached is not None and cached.content == original_tex


def test_multiple_preamble_patches_allowed_and_line_prefix_in_replace_rejected() -> None:
    doc = "\\documentclass{article}\n\\begin{document}\nHello.\n\\end{document}\n"
    p1, _, err1 = resolve_patch(
        doc,
        file_id="f1",
        file_path="main.tex",
        kind="insert_preamble",
        search_text="",
        replace_text="\\usepackage{booktabs}",
        title="Add booktabs",
    )
    p2, _, err2 = resolve_patch(
        doc,
        file_id="f1",
        file_path="main.tex",
        kind="insert_preamble",
        search_text="",
        replace_text="\\usepackage{multirow}",
        title="Add multirow",
    )
    assert err1 is None and p1 is not None
    assert err2 is None and p2 is not None
    assert check_patch_overlap([p1], p2) is None
    assert check_patch_overlap([p1], p1) is not None

    bad_patch, _, bad_err = resolve_patch(
        doc,
        file_id="f1",
        file_path="main.tex",
        kind="replace",
        search_text="Hello.",
        replace_text="L003: Replaced.",
        title="Accidental line prefix",
    )
    assert bad_patch is None and bad_err is not None and "L###:" in bad_err


def test_validator_catches_inverted_braces_and_case_insensitive_cite_keys() -> None:
    orig = "\\documentclass{article}\n\\begin{document}\nHello world.\n\\end{document}\n"
    inverted = "\\documentclass{article}\n\\begin{document}\nHello } { world.\n\\end{document}\n"
    val_bad = validate_patched_latex(orig, inverted)
    assert val_bad.ok is False
    assert any("Unbalanced braces" in e for e in val_bad.errors)

    cited = orig.replace("Hello world.", "See \\cite{Vaswani2017}.")
    val_cite = validate_patched_latex(
        orig,
        cited,
        known_cite_keys=frozenset({"vaswani2017"}),
    )
    assert val_cite.ok is True
    assert val_cite.warnings == ()


def test_get_cached_file_does_not_match_wrong_directory_by_basename() -> None:
    runtime = EditorToolRuntime(gateway=None, scope=EditorScope())  # type: ignore[arg-type]
    runtime.put_cached_file(file_id="f1", file_path="sections/intro.tex", content="Sec intro")
    assert runtime.get_cached_file(file_path="intro.tex") is not None
    assert runtime.get_cached_file(file_path="appendix/intro.tex") is None


def test_audit_walker_excludes_sty_and_orphan_words_while_reading_sty_packages() -> None:
    files = {
        "main.tex": (
            "\\documentclass{article}\n"
            "\\usepackage{mystyle}\n"
            "\\begin{document}\n"
            "\\section{Intro}\\label{sec:intro}\n"
            "One two three four five.\n"
            "\\begin{tabular}{cc}\\toprule 1 & 2 \\\\\\bottomrule\\end{tabular}\n"
            "See \\ref{sec:orphan}.\n"
            "\\end{document}\n"
        ),
        "mystyle.sty": (
            "\\RequirePackage{booktabs}\n"
            "\\section{Fake Sty Heading}\\label{sec:sty}\n" + " ".join(["word"] * 50)
        ),
        "sections/orphan.tex": (
            "Leading orphan words before heading.\n"
            "\\section{Orphan}\\label{sec:orphan}\n" + " ".join(["orphan"] * 40)
        ),
    }
    report = audit_page_structure(files, root_file_hint="main.tex")
    assert [n.title for n in report.outline] == ["Intro"]
    assert report.total_words_approx < 20
    assert report.orphan_tex_files == ("sections/orphan.tex",)
    assert [r.key for r in report.undefined_refs] == ["sec:orphan"]
    assert report.missing_packages == ()


def test_citation_audit_escaped_percent_vietnamese_cues_and_child_preamble_guard() -> None:
    tex = (
        "\\begin{document}\n"
        "\\section{Thực nghiệm}\n"
        "Phương pháp trước đó cải thiện độ chính xác thêm 14.5\\% trên tập chuẩn.\n"
        "Trong nghiên cứu này, chúng tôi đạt 96.2\\% như thể hiện ở Bảng 1.\n"
        "\\end{document}\n"
    )
    report = audit_citation_gaps(tex, file_path="eval.tex")
    assert len(report.unsupported_claims) == 1
    assert "14.5\\%" in report.unsupported_claims[0].sentence

    child_summary = extract_preamble_summary(
        "\\section{Method}\n\\newcommand{\\localfoo}{1}\nPlain child file.\n"
    )
    assert child_summary.document_class == ""
    assert child_summary.custom_macros == ()
    assert child_summary.raw_excerpt == ""


def test_cross_file_viewport_and_selection_diagnostic_filtering() -> None:
    lines = (
        ["\\documentclass{article}", "\\begin{document}"]
        + [f"Line {i}" for i in range(1, 260)]
        + ["\\end{document}"]
    )
    snap = build_editor_context_snapshot(
        {
            "active_file_path": "main.tex",
            "file_content": "\n".join(lines),
            "compile_errors": [
                {
                    "file": "sections/other.tex",
                    "line": 240,
                    "severity": "error",
                    "message": "Other err",
                },
            ],
        },
        viewport_radius_lines=10,
    )
    assert snap.viewport_start_line == 1

    sel_snap = build_editor_context_snapshot(
        {
            "active_file_path": "main.tex",
            "file_content": "\n".join(lines),
            "selection": "Line 20",
            "selection_start_line": 22,
            "selection_end_line": 22,
            "compile_errors": [
                {
                    "file": "main.tex",
                    "line": 200,
                    "severity": "warning",
                    "message": "Overfull hbox",
                },
            ],
        }
    )
    rendered = format_context_for_prompt(sel_snap)
    assert "Overfull hbox" not in rendered
    assert "unrelated compiler" in build_synthesizer_prompt(has_patches=True, has_citations=False)


@pytest.mark.asyncio
async def test_github_artifact_client_encoding_traversal_and_half_open_breaker() -> None:
    seen_urls: list[str] = []
    b64 = base64.b64encode(b"m,v\nA,1\n").decode("ascii")
    mode = {"status": 502}

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if mode["status"] != 200:
            return httpx.Response(mode["status"], json={"message": "err"})
        return httpx.Response(200, json={"encoding": "base64", "content": b64, "sha": "a" * 40})

    cb = CircuitBreaker(
        "github",
        CircuitBreakerConfig(
            failure_threshold=1,
            recovery_timeout_seconds=0.01,
            half_open_max_calls=1,
        ),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gh = HttpGitHubArtifactClient(http_client=client, circuit_breaker=cb)

        with pytest.raises(GitHubArtifactError):
            await gh.fetch_artifact(repo="org/repo", path="../secret.csv")
        with pytest.raises(GitHubArtifactError):
            await gh.fetch_artifact(repo="org/repo", path="eval/res.csv", ref="main..HEAD")

        # 502 trips circuit -> wait 20ms -> HALF_OPEN
        with pytest.raises(GitHubArtifactError):
            await gh.fetch_artifact(repo="org/repo", path="eval/res.csv")
        await asyncio.sleep(0.02)
        assert cb.state == CircuitState.HALF_OPEN

        # Non-transient 404 in HALF_OPEN must close/release probe rather than wedging HALF_OPEN
        mode["status"] = 404
        with pytest.raises(GitHubArtifactError):
            await gh.fetch_artifact(repo="org/repo", path="eval/missing.csv")
        assert cb.state == CircuitState.CLOSED

        mode["status"] = 200
        art = await gh.fetch_artifact(repo="org/repo", path="dir a/res.csv", ref="feat/x#1")
        assert art.format == "csv"
        assert "dir%20a/res.csv?ref=feat%2Fx%231" in seen_urls[-2]
        assert "/commits/feat%2Fx%231" in seen_urls[-1]


def test_format_observations_block_with_patches_does_not_leak_patch_lines() -> None:
    obs = format_observations_block(
        query="xóa câu trong abstract",
        context_snapshot_text="",
        observations=[
            {"tool": "propose_edit", "status": "ok", "data": {"patch_id": "patch-12345"}}
        ],
        patches=[
            {
                "id": "patch-12345",
                "file_path": "main.tex",
                "from_line": 10,
                "to_line": 10,
                "title": "Remove placeholder abstract sentence",
                "rationale": "User requested deleting this sentence",
            }
        ],
    )
    # Architectural requirement: synthesizer observations must NOT contain patch lines, line spans, or patch IDs
    assert "patch-12345" not in obs
    assert "L10-L10" not in obs
    assert "Verified Patch Proposals Ready for UI" not in obs
    assert "interactive UI review widgets" in obs


@pytest.mark.asyncio
async def test_synthesize_response_fast_path_when_patches_present_without_draft() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from ai.agents.editor.capabilities.tools.application import EditorApplication
    from ai.agents.editor.workflow.contracts import EditorAgentConfig
    from ai.agents.editor.workflow.nodes import EditorWorkflowNodes
    from ai.agents.editor.workflow.state import EditorState

    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock()

    runner = EditorWorkflowNodes(
        llm=mock_llm,
        app=EditorApplication(gateway=MagicMock(), tool_registry=MagicMock()),
        agent_config=EditorAgentConfig(),
    )

    state: EditorState = {
        "patches": [
            {
                "id": "patch-abc",
                "file_path": "main.tex",
                "title": "Xóa câu trong abstract",
            }
        ],
        "draft_answer": "",
        "query": "xóa câu này đi",
    }

    result = await runner.synthesize_response(state, {})
    # Must return fast-path answer without invoking LLM
    mock_llm.ainvoke.assert_not_called()
    assert result["final_answer"] == "Xóa câu trong abstract (`main.tex`)."

    en_state: EditorState = {
        "patches": [
            {
                "id": "patch-en",
                "file_path": "main.tex",
                "title": "Fix abstract typo",
            }
        ],
        "draft_answer": "",
        "query": "Fix the typo in the abstract",
    }
    en_result = await runner.synthesize_response(en_state, {})
    mock_llm.ainvoke.assert_not_called()
    assert en_result["final_answer"] == "Fix abstract typo (`main.tex`)."


@pytest.mark.asyncio
async def test_plan_and_act_sees_prior_ok_observations_when_patches_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from langchain_core.messages import AIMessage

    from ai.agents.editor.capabilities.tools.application import EditorApplication
    from ai.agents.editor.capabilities.tools.registry import build_default_editor_tool_registry
    from ai.agents.editor.workflow import nodes as editor_nodes_mod
    from ai.agents.editor.workflow.contracts import EditorAgentConfig
    from ai.agents.editor.workflow.nodes import EditorWorkflowNodes
    from ai.agents.editor.workflow.state import EditorState

    captured_prompts: list[str] = []
    recorded_for_synthesis: list[bool] = []
    orig_format = editor_nodes_mod.format_observations_block

    def _spy_format(**kwargs: Any) -> str:
        recorded_for_synthesis.append(bool(kwargs.get("for_synthesis")))
        return orig_format(**kwargs)

    monkeypatch.setattr(editor_nodes_mod, "format_observations_block", _spy_format)

    async def _fake_ainvoke(messages: list[Any], config: Any = None) -> AIMessage:
        del config
        captured_prompts.append(str(messages[-1].content))
        return AIMessage(content='{"action": "respond", "answer": "Done."}')

    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=_fake_ainvoke)
    mock_llm.bind_tools = MagicMock(return_value=mock_llm)

    runner = EditorWorkflowNodes(
        llm=mock_llm,
        app=EditorApplication(
            gateway=MagicMock(),
            tool_registry=build_default_editor_tool_registry(),
        ),
        agent_config=EditorAgentConfig(),
    )

    state: EditorState = {
        "query": "verify and edit section 2",
        "context_snapshot_text": "Active File: main.tex",
        "observations": [
            {"tool": "read_file", "status": "ok", "data": {"file_path": "sections/method.tex"}},
            {"tool": "propose_edit", "status": "ok", "data": {"patch_id": "patch-999"}},
        ],
        "patches": [{"id": "patch-999", "file_path": "main.tex", "title": "Fix intro"}],
        "draft_answer": "",
        "step": 1,
    }

    await runner.plan_and_act(state, {})
    assert recorded_for_synthesis == [False]
    assert "sections/method.tex" in captured_prompts[0]
    assert "patch-999" in captured_prompts[0]

    # When synthesis invokes LLM (no fast-path patches/draft), it explicitly passes for_synthesis=True
    synth_state: EditorState = {**state, "patches": []}
    await runner.synthesize_response(synth_state, {})
    assert recorded_for_synthesis == [False, True]

    # Direct check: for_synthesis=True hides ok observations when patches exist; for_synthesis=False keeps them
    obs_list = state["observations"]
    patches_list = state["patches"]
    assert "patch-999" in orig_format(
        query="q",
        context_snapshot_text="",
        observations=obs_list,
        patches=patches_list,
        for_synthesis=False,
    )
    assert "patch-999" not in orig_format(
        query="q",
        context_snapshot_text="",
        observations=obs_list,
        patches=patches_list,
        for_synthesis=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda req: httpx.ConnectError("connection refused", request=req),
        lambda req: httpx.ReadError("stream reset", request=req),
        lambda req: httpx.RemoteProtocolError("bad chunk", request=req),
    ],
)
async def test_github_artifact_client_network_and_protocol_errors_trip_breaker(
    exc_factory: Any,
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise exc_factory(req)

    cb = CircuitBreaker(
        "github-net",
        CircuitBreakerConfig(failure_threshold=1, recovery_timeout_seconds=60.0),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gh = HttpGitHubArtifactClient(http_client=client, circuit_breaker=cb)
        with pytest.raises(GitHubArtifactError, match="Network error querying GitHub"):
            await gh.fetch_artifact(repo="org/repo", path="eval/res.csv")

    assert cb.state == CircuitState.OPEN
