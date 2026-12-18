"""Automated verification suite for core Flux AI user use cases (UC-04..UC-23)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from ai.agents.editor.adapters.gateway.contracts import (
    EditorDocument,
    EditorFileInfo,
    EditorGateway,
    EditorScope,
)
from ai.agents.editor.capabilities.tools.contracts import EditorToolRuntime
from ai.agents.editor.capabilities.tools.registry import (
    build_default_editor_tool_registry,
)
from ai.agents.editor.capabilities.tools.table import (
    InsertResultsTableArgs,
    handle_insert_results_table,
)
from ai.harness.governance.policy import DEFAULT_POLICIES, PolicyContext
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.routing.decision import RouteDecision


def _full_registry() -> AgentRegistry:
    async def _noop_handler(_state: Any, _instruction: str) -> dict[str, Any]:
        return {}

    return AgentRegistry(
        [
            AgentDefinition(name=name, description=str(name), handler=_noop_handler)
            for name in (
                AgentName.EDITOR,
                AgentName.RAG,
                AgentName.LIBRARY,
                AgentName.PROJECT,
                AgentName.WEB_SEARCH,
            )
        ]
    )


def test_uc11_web_off_never_forces_web_search() -> None:
    """UC-11: General question with Web OFF stays `direct`."""
    ctx = PolicyContext(
        query="Giải thích cơ chế Attention trong Transformer",
        request_context={},
        prior_outputs=(),
        registry=_full_registry(),
        has_delegation_token=True,
    )
    decision = DEFAULT_POLICIES.apply(RouteDecision(mode="direct"), ctx)
    assert decision.mode == "direct"


def test_uc12_web_on_enforces_web_search_agent() -> None:
    """UC-12: When Web toggle is ON, round-1 `direct` upgrades to `web_search_agent`."""
    ctx = PolicyContext(
        query="Giá vàng hôm nay",
        request_context={"search_mode": "web"},
        prior_outputs=(),
        registry=_full_registry(),
        has_delegation_token=True,
    )
    decision = DEFAULT_POLICIES.apply(RouteDecision(mode="direct"), ctx)
    assert decision.mode == "delegate"
    assert [t.agent for t in decision.targets] == [AgentName.WEB_SEARCH]


def test_uc14_attached_pdf_forces_rag_before_editor() -> None:
    """UC-14: Attached PDF forces `rag_agent` prerequisite before downstream `editor_agent`."""
    ctx = PolicyContext(
        query="Tóm tắt mục 3 trong file đính kèm rồi chèn vào bài",
        request_context={
            "page_id": "page-1",
            "attached_sources": [{"source_id": "src-1", "title": "paper.pdf"}],
        },
        prior_outputs=(),
        registry=_full_registry(),
        has_delegation_token=True,
    )
    initial = RouteDecision(
        mode="delegate",
        targets=(AgentTaskAssignment(agent=AgentName.EDITOR, instruction=ctx.query),),
    )
    decision = DEFAULT_POLICIES.apply(initial, ctx)
    assert decision.mode == "delegate"
    assert [t.agent for t in decision.targets] == [AgentName.RAG]
    assert decision.needs_followup is True


def test_uc18_post_rag_forces_editor_for_active_page_insert() -> None:
    """UC-18: After `rag_agent` completes, Round 2 enforces `editor_agent`."""
    ctx = PolicyContext(
        query="Tóm tắt mục 3 rồi chèn vào bài",
        request_context={"page_id": "page-1"},
        prior_outputs=(AgentResult(agent=AgentName.RAG, summary="Section 3 summary"),),
        registry=_full_registry(),
        has_delegation_token=True,
    )
    decision = DEFAULT_POLICIES.apply(RouteDecision(mode="synthesize"), ctx)
    assert decision.mode == "delegate"
    assert [t.agent for t in decision.targets] == [AgentName.EDITOR]


def test_uc22_github_results_with_web_off_overrides_mistaken_web_search() -> None:
    """UC-22: GitHub request in active Editor with Web OFF overrides mistaken `web_search_agent`."""
    ctx = PolicyContext(
        query="hiện tại github tôi có 1 file kết quả thực nghiệm tôi cần bạn lấy nó đưa vào sau II",
        request_context={"page_id": "page-1", "active_file_path": "main.tex"},
        prior_outputs=(),
        registry=_full_registry(),
        has_delegation_token=True,
    )
    mistaken = RouteDecision(
        mode="delegate",
        targets=(AgentTaskAssignment(agent=AgentName.WEB_SEARCH, instruction=ctx.query),),
    )
    decision = DEFAULT_POLICIES.apply(mistaken, ctx)
    assert decision.mode == "delegate"
    assert [t.agent for t in decision.targets] == [AgentName.EDITOR]


def test_uc04_missing_delegation_token_blocks_auth_gated_agents() -> None:
    """UC-04/Auth: Without delegation token, `project_agent` is dropped cleanly."""
    ctx = PolicyContext(
        query="Liệt kê task của tôi",
        request_context={},
        prior_outputs=(),
        registry=_full_registry(),
        has_delegation_token=False,
    )
    initial = RouteDecision(
        mode="delegate",
        targets=(AgentTaskAssignment(agent=AgentName.PROJECT, instruction=ctx.query),),
    )
    decision = DEFAULT_POLICIES.apply(initial, ctx)
    assert AgentName.PROJECT not in [t.agent for t in decision.targets]


def test_uc23_push_to_github_is_mandatory_hitl_write() -> None:
    """UC-23: `push_to_github` must always be HITL-gated (`write`, non-idempotent) with clear prompt."""
    registry = build_default_editor_tool_registry()
    spec = registry.get("push_to_github")
    assert spec is not None
    assert spec.risk_tier == "write"
    assert spec.idempotent is False
    msg = spec.format_confirmation(
        {
            "repo_full_name": "thanhngo92/flux_editor",
            "branch": "main",
            "commit_message": "Add MLP benchmark table",
        }
    )
    assert "thanhngo92/flux_editor" in msg
    assert "main" in msg
    assert "Add MLP benchmark table" in msg


@pytest.mark.asyncio
async def test_uc22b_insert_results_table_uses_linked_oauth_gateway() -> None:
    """UC-22b: `insert_results_table` reads private/linked repo via Backend OAuth and produces patch."""

    class _FakeLinkedGateway:
        def __init__(self) -> None:
            self.read_github_calls: list[str] = []

        async def list_files(
            self, scope: EditorScope, *, include_content: bool = False
        ) -> list[EditorFileInfo]:
            del scope, include_content
            return [EditorFileInfo(id="doc-1", path="main.tex", is_root=True)]

        async def read_file(self, scope: EditorScope, doc_id: str) -> EditorDocument:
            del scope
            return EditorDocument(
                id=doc_id,
                path="main.tex",
                content=(
                    "\\documentclass{article}\n"
                    "\\begin{document}\n"
                    "\\section{Preliminary Observations}\n"
                    "Baseline text.\n"
                    "\\end{document}\n"
                ),
            )

        async def get_github_link(self, scope: EditorScope) -> dict[str, Any]:
            del scope
            return {
                "isConnected": True,
                "link": {"repoFullName": "thanhngo92/flux_editor", "branch": "main"},
            }

        async def list_github_files(
            self, scope: EditorScope, *, branch: str | None = None
        ) -> dict[str, Any]:
            del scope, branch
            return {
                "repoFullName": "thanhngo92/flux_editor",
                "branch": "main",
                "commitSha": "abc1234567890",
                "files": ["main.tex", "eval/mlp_results.csv"],
            }

        async def read_github_file(
            self, scope: EditorScope, *, path: str, ref: str | None = None
        ) -> dict[str, Any]:
            del scope, ref
            self.read_github_calls.append(path)
            return {
                "repoFullName": "thanhngo92/flux_editor",
                "branch": "main",
                "commitSha": "abc1234567890",
                "path": path,
                "content": "Model,Accuracy (%)\nMLP-16,83.67\nMLP-128-64,99.00\n",
                "url": "https://github.com/thanhngo92/flux_editor/blob/main/eval/mlp_results.csv",
            }

        async def push_to_github(
            self, scope: EditorScope, *, commit_message: str, branch: str | None = None
        ) -> dict[str, Any]:
            del scope, commit_message, branch
            return {"success": True}

    gw = _FakeLinkedGateway()
    runtime = EditorToolRuntime(
        gateway=cast(EditorGateway, gw),
        scope=EditorScope(page_id="page-1", space_id="space-1", active_file_path="main.tex"),
    )
    res = await handle_insert_results_table(
        runtime,
        InsertResultsTableArgs(
            file_path="eval/mlp_results.csv",
            target_section="Preliminary Observations",
        ),
    )
    assert res.status == "ok"
    assert res.patch is not None
    assert gw.read_github_calls == ["eval/mlp_results.csv"]
    assert "\\begin{table}" in res.patch.replace_text
    assert "99.00" in res.patch.replace_text
