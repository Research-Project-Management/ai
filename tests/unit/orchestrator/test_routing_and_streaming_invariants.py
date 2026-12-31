"""Unit tests for orchestrator streaming tags, global citation remapping, routing policies, and rewind."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import TAG_NOSTREAM

from ai.orchestrator.context.history.rewind import list_thread_checkpoints
from ai.orchestrator.governance.guards import DefaultInputGuard
from ai.orchestrator.governance.routing import DEFAULT_POLICIES, PolicyContext
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.pipeline.synthesizer.synthesis import (
    merge_specialist_artifacts,
    prepare_synthesis_bundle,
)
from ai.orchestrator.prompting.answer import ANSWER_RESPOND_SYSTEM_PROMPT
from ai.shared.citations.markers import sanitize_citation_markers
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.input import InputGuardViolation
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.workflow.state import WorkflowState


@pytest.mark.asyncio
async def test_round2_specialist_receives_nostream_tag_to_prevent_double_streaming() -> None:
    seen_tags: dict[str, list[str]] = {}

    async def r1_handler(_state: WorkflowState, config: RunnableConfig) -> AgentResult:
        seen_tags["r1"] = list(config.get("tags") or ())
        return AgentResult(agent="rag_agent", content="Found doc", is_final=True)

    async def r2_handler(_state: WorkflowState, config: RunnableConfig) -> AgentResult:
        seen_tags["r2"] = list(config.get("tags") or ())
        return AgentResult(agent="editor_agent", content="Patched doc", is_final=True)

    step = {"n": 0}

    def _router(_inp: LanguageModelInput) -> AIMessage:
        step["n"] += 1
        if step["n"] == 1:
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "agent",
                        "targets": [{"agent": "rag_agent", "instruction": "Read"}],
                        "needs_followup": True,
                    }
                )
            )
        return AIMessage(
            content=json.dumps(
                {
                    "mode": "agent",
                    "targets": [{"agent": "editor_agent", "instruction": "Edit"}],
                    "needs_followup": False,
                }
            )
        )

    registry = AgentRegistry(
        [
            AgentDefinition(name="rag_agent", description="RAG", handler=r1_handler),
            AgentDefinition(name="editor_agent", description="Editor", handler=r2_handler),
        ]
    )
    graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Combined final answer")),
        orchestrator_llm=RunnableLambda(_router),
        registry=registry,
        max_rounds=3,
    )
    await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Read then edit")],
            "context": {"file_content": "\\section{Intro}"},
        }
    )

    assert TAG_NOSTREAM in seen_tags["r1"]
    # Round-2 specialist MUST also have TAG_NOSTREAM because prior agent_outputs exist!
    assert TAG_NOSTREAM in seen_tags["r2"]


def test_synthesizer_prompt_remaps_inline_citations_globally_and_includes_snippets() -> None:
    prompt, _ = prepare_synthesis_bundle(
        [
            AgentResult(
                agent="rag_agent",
                content="Internal latency is 12ms [[cite:4]].",
                artifacts={"grounding_status": "not_assessed"},
                citations=(
                    CitationItem(
                        index=4,
                        source_id="doc-a",
                        title="Internal Report",
                        page=3,
                        snippet="Measured p95 internal latency of 12ms.",
                    ),
                ),
            ),
            AgentResult(
                agent="web_search_agent",
                content="Public baseline is 28ms [[cite:1]].",
                citations=(
                    CitationItem(
                        index=1,
                        source_id="https://example.org/bench",
                        title="Public Benchmark",
                        url="https://example.org/bench",
                        snippet="Standard baseline p95 is 28ms.",
                    ),
                ),
            ),
        ]
    )
    assert "Internal latency is 12ms [[cite:1]]." in prompt
    assert "Public baseline is 28ms [[cite:2]]." in prompt
    assert "Measured p95 internal latency of 12ms." in prompt
    assert "Standard baseline p95 is 28ms." in prompt
    assert "GROUNDING_NOT_ASSESSED" in prompt


def test_synthesizer_aggregates_grounding_status_conservatively() -> None:
    merged = merge_specialist_artifacts(
        [
            AgentResult(agent="rag_agent", artifacts={"grounding_status": "grounded"}),
            AgentResult(agent="web_search_agent", artifacts={"grounding_status": "not_assessed"}),
        ]
    )

    assert merged["grounding_status"] == "not_assessed"


def test_synthesizer_deduplicates_unhashable_artifacts_without_reordering() -> None:
    merged = merge_specialist_artifacts(
        [
            AgentResult(
                agent="editor_agent",
                artifacts={
                    "editor_patches": [{"path": "a.tex", "content": "one"}],
                    "verified_entities": {"paper": ["p1", "p2"]},
                },
            ),
            AgentResult(
                agent="project_agent",
                artifacts={
                    "editor_patches": [
                        {"content": "one", "path": "a.tex"},
                        {"path": "b.tex", "content": "two"},
                    ],
                    "verified_entities": {"paper": ["p2", "p3"]},
                },
            ),
        ]
    )

    assert merged["editor_patches"] == [
        {"path": "a.tex", "content": "one"},
        {"path": "b.tex", "content": "two"},
    ]
    assert merged["verified_entities"] == {"paper": ["p1", "p2", "p3"]}


def test_sanitize_citation_markers_preserves_code_indentation_and_tables() -> None:
    raw = (
        "Claim with phantom [[cite:99]] here.\n"
        "```python\n"
        "def compute():\n"
        "    x = 1    # aligned comment\n"
        "```\n"
    )
    cleaned, valid_cnt, phantom_cnt = sanitize_citation_markers(raw, valid_indices=frozenset({1}))
    assert valid_cnt == 0
    assert phantom_cnt == 1
    assert "Claim with phantom here.\n" in cleaned
    assert "    x = 1    # aligned comment\n" in cleaned


def test_active_editor_policy_conceptual_questions_vietnamese_verbs_and_answer_prompt() -> None:
    async def _noop(_s: WorkflowState, _c: RunnableConfig) -> str:
        return "ok"

    registry = AgentRegistry(
        [AgentDefinition(name=AgentName.EDITOR, description="Editor", handler=_noop)]
    )
    direct = RouteDecision(mode="answer", reasoning="router")
    ed_ctx = {"page_id": "page-1", "active_file_path": "main.tex"}

    # Conceptual/math questions stay direct even when a page is open
    for conceptual_q in (
        "how do I integrate x^2 sin(x) dx?",
        "what is the update rule in Adam?",
        "explain attention mechanism",
        "tại sao cần chuẩn hóa dữ liệu?",
        "backpropagation là gì?",
        "cách áp dụng định lý Bayes trong bài toán phân loại",
    ):
        res = DEFAULT_POLICIES.apply(
            direct,
            PolicyContext(
                query=conceptual_q,
                request_context=ed_ctx,
                prior_outputs=(),
                registry=registry,
            ),
        )
        assert res.mode == "answer", f"Hijacked conceptual query: {conceptual_q}"

    # Explicit intent_hint="answer" is never overridden
    hinted = DEFAULT_POLICIES.apply(
        direct,
        PolicyContext(
            query="viết lại đoạn mở đầu",
            request_context=ed_ctx,
            prior_outputs=(),
            registry=registry,
            intent_hint="answer",
        ),
    )
    assert hinted.mode == "answer"

    # Vietnamese edit verbs upgrade round-1 direct fallback to editor_agent
    for edit_q in (
        "xóa đoạn kết luận thừa",
        "viết lại câu đầu tiên cho rõ hơn",
        "thêm đoạn giới thiệu vào bài",
        "rút gọn phần phương pháp",
    ):
        upgraded = DEFAULT_POLICIES.apply(
            direct,
            PolicyContext(
                query=edit_q,
                request_context=ed_ctx,
                prior_outputs=(),
                registry=registry,
                has_delegation_token=True,
            ),
        )
        assert upgraded.mode == "agent", f"Missed edit query: {edit_q}"
        assert upgraded.targets[0].agent == AgentName.EDITOR

    assert "_agent" not in ANSWER_RESPOND_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_default_input_guard_50k_limit_and_latest_user_non_blank() -> None:
    guard = DefaultInputGuard()
    ok = await guard.validate_messages([HumanMessage(content="a" * 40_000)], {})
    assert len(str(ok[0].content)) == 40_000

    with pytest.raises(InputGuardViolation, match="50000"):
        await guard.validate_messages([HumanMessage(content="a" * 50_001)], {})

    with pytest.raises(InputGuardViolation, match="Latest user message"):
        await guard.validate_messages(
            [
                HumanMessage(content="earlier valid message"),
                AIMessage(content="assistant reply"),
                HumanMessage(content="   \n\t  "),
            ],
            {},
        )


@pytest.mark.asyncio
async def test_list_thread_checkpoints_excludes_mid_turn_supersteps() -> None:
    saver = MemorySaver()
    graph = build_root_graph(
        registry=AgentRegistry(),
        default_llm=RunnableLambda(lambda _m: AIMessage(content="ok")),
        orchestrator_llm=RunnableLambda(
            lambda _m: AIMessage(content='{"mode":"answer","targets":[]}')
        ),
        checkpointer=saver,
    )
    cfg: RunnableConfig = {
        "configurable": {"thread_id": "th-boundary"},
        "metadata": {"space_id": "sp-1"},
    }
    await graph.ainvoke({"messages": [HumanMessage(content="first")]}, config=cfg)
    await graph.ainvoke({"messages": [HumanMessage(content="second")]}, config=cfg)

    raw_history = [
        s async for s in graph.aget_state_history({"configurable": {"thread_id": "th-boundary"}})
    ]
    assert len(raw_history) > 2

    completed: list[Any] = await list_thread_checkpoints(graph, chat_id="th-boundary", limit=20)
    assert len(completed) == 2
    assert [c.message_count for c in completed] == [4, 2]


def _make_rag_web_registry() -> AgentRegistry:
    async def _noop(_s: Any, _c: Any) -> dict[str, Any]:
        return {"content": "ok"}

    return AgentRegistry(
        (
            AgentDefinition(name=AgentName.RAG, description="Workspace RAG", handler=_noop),
            AgentDefinition(name=AgentName.WEB_SEARCH, description="Web search", handler=_noop),
        )
    )


def test_web_fallback_routes_once_when_rag_abstains_and_web_enabled() -> None:
    from ai.orchestrator.governance.routing import (
        DEFAULT_POLICIES,
        PolicyContext,
        should_fallback_rag_to_web,
    )
    from ai.shared.contracts.agents.result import AgentResult
    from ai.shared.contracts.routing.decision import RouteDecision

    registry = _make_rag_web_registry()
    rag_abstain = AgentResult(
        agent=AgentName.RAG,
        content="No matching docs in workspace.",
        artifacts={"abstained": True},
    )
    web_ctx = {"allowed_domains": ["*"]}

    assert should_fallback_rag_to_web([rag_abstain], web_ctx, registry) is True

    decision = DEFAULT_POLICIES.apply(
        RouteDecision(mode="answer", reasoning="done"),
        PolicyContext(
            query="Has Flux published any papers at EASE?",
            request_context=web_ctx,
            prior_outputs=(rag_abstain,),
            registry=registry,
        ),
    )
    assert decision.mode == "agent"
    assert len(decision.targets) == 1
    assert decision.targets[0].agent == AgentName.WEB_SEARCH
    assert decision.needs_followup is False

    # Once web_search_agent has already run, fallback must NOT loop.
    web_done = AgentResult(agent=AgentName.WEB_SEARCH, content="Web findings.")
    assert should_fallback_rag_to_web([rag_abstain, web_done], web_ctx, registry) is False


def test_web_fallback_stays_closed_box_when_web_disabled() -> None:
    from ai.orchestrator.governance.routing import (
        DEFAULT_POLICIES,
        PolicyContext,
        should_fallback_rag_to_web,
    )
    from ai.shared.contracts.agents.result import AgentResult
    from ai.shared.contracts.routing.decision import RouteDecision

    registry = _make_rag_web_registry()
    rag_abstain = AgentResult(
        agent=AgentName.RAG,
        content="No matching docs in workspace.",
        artifacts={"abstained": True},
    )

    assert should_fallback_rag_to_web([rag_abstain], {}, registry) is False

    decision = DEFAULT_POLICIES.apply(
        RouteDecision(mode="answer", reasoning="no web"),
        PolicyContext(
            query="Internal project status",
            request_context={},
            prior_outputs=(rag_abstain,),
            registry=registry,
        ),
    )
    assert decision.mode == "answer"


def test_web_fallback_skips_when_rag_has_grounded_evidence() -> None:
    from ai.orchestrator.governance.routing import should_fallback_rag_to_web
    from ai.shared.contracts.agents.result import AgentResult

    registry = _make_rag_web_registry()
    rag_ok = AgentResult(
        agent=AgentName.RAG,
        content="Found grounded answer in Space docs.",
        artifacts={"abstained": False},
    )
    assert should_fallback_rag_to_web([rag_ok], {"allowed_domains": ["*"]}, registry) is False


def test_explicit_web_scope_policy_upgrades_round1_direct_to_web_search() -> None:
    from ai.orchestrator.governance.routing import DEFAULT_POLICIES, PolicyContext
    from ai.shared.contracts.agents.assignment import AgentTaskAssignment
    from ai.shared.contracts.routing.decision import RouteDecision

    registry = _make_rag_web_registry()
    direct_decision = RouteDecision(mode="answer", response_tier="fast", reasoning="quick")

    for web_ctx in (
        {"search_mode": "web", "allowed_domains": ["*"]},
        {"search_mode": "scholar"},
        {"allowed_domains": ["*"]},
    ):
        upgraded = DEFAULT_POLICIES.apply(
            direct_decision,
            PolicyContext(
                query="Sơn Tùng ra MV mới chưa?",
                request_context=web_ctx,
                prior_outputs=(),
                registry=registry,
            ),
        )
        assert upgraded.mode == "agent"
        assert len(upgraded.targets) == 1
        assert upgraded.targets[0].agent == AgentName.WEB_SEARCH
        assert upgraded.targets[0].instruction == "Sơn Tùng ra MV mới chưa?"

    # Explicit direct intent_hint or disabled web scope must stay direct.
    stays_direct = DEFAULT_POLICIES.apply(
        direct_decision,
        PolicyContext(
            query="Sơn Tùng ra MV mới chưa?",
            request_context={"search_mode": "web"},
            prior_outputs=(),
            registry=registry,
            intent_hint="answer",
        ),
    )
    assert stays_direct.mode == "answer"

    # Existing specialist delegation is preserved (Web fallback policy triggers if RAG abstains).
    rag_decision = RouteDecision(
        mode="agent",
        targets=(AgentTaskAssignment(agent=AgentName.RAG, instruction="check docs"),),
    )
    preserved = DEFAULT_POLICIES.apply(
        rag_decision,
        PolicyContext(
            query="check docs",
            request_context={"search_mode": "web"},
            prior_outputs=(),
            registry=registry,
        ),
    )
    assert preserved.targets[0].agent == AgentName.RAG
