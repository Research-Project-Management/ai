"""Integration tests for Phase 1 Multi-Agent L4 capabilities under `HarnessProfile.bare()`."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from ai.agents.library.adapters.gateway.contracts import LibraryGateway
from ai.agents.library.module import build_library_module
from ai.agents.web_search.module import build_web_search_module
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.pipeline.synthesizer.synthesis import prepare_synthesis_bundle
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.mcp import McpServerConfig, McpSpaceRegistry, McpTransport
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.tools import space_mcp_tools


def _prompt_text(inp: LanguageModelInput) -> str:
    if isinstance(inp, list):
        return "\n".join(str(getattr(m, "content", m)) for m in inp)
    return str(inp)


@pytest.mark.asyncio
async def test_typed_planned_stages_drives_three_round_dag_under_bare_profile() -> None:
    """`planned_stages` executes a 3-stage parallel+sequential DAG under `bare` with non-English summary."""
    executed_order: list[str] = []

    def _make_worker(name: str) -> Any:
        async def _worker(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
            executed_order.append(name)
            return AgentResult(
                agent=name,
                content=f"{name} completed.",
                usage=RunUsage(input_tokens=40, output_tokens=10, total_tokens=50),
                is_final=True,
            )

        return _worker

    registry = AgentRegistry(
        [
            AgentDefinition(name="rag_agent", description="RAG", handler=_make_worker("rag_agent")),
            AgentDefinition(
                name="library_agent", description="Library", handler=_make_worker("library_agent")
            ),
            AgentDefinition(
                name="experiment_agent",
                description="Experiments",
                handler=_make_worker("experiment_agent"),
            ),
            AgentDefinition(
                name="editor_agent", description="Editor", handler=_make_worker("editor_agent")
            ),
        ]
    )

    supervisor_prompts: list[str] = []

    def _router_fn(inp: LanguageModelInput) -> AIMessage:
        sys_txt = ""
        if isinstance(inp, list):
            for msg in inp:
                if isinstance(msg, SystemMessage):
                    sys_txt = str(msg.content)
                    break
        supervisor_prompts.append(sys_txt)
        call_no = len(supervisor_prompts)
        if call_no == 1:
            # Notice plan_summary is pure Vietnamese with ZERO agent variable names!
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {"agent": "rag_agent", "instruction": "Đọc tài liệu đính kèm"},
                            {"agent": "library_agent", "instruction": "Tra danh mục trích dẫn"},
                        ],
                        "planned_stages": [
                            ["rag_agent", "library_agent"],
                            ["experiment_agent"],
                            ["editor_agent"],
                        ],
                        "plan_summary": "Bước 1 đọc tài liệu -> Bước 2 kiểm định số liệu -> Bước 3 cập nhật bài viết",
                    }
                )
            )
        if call_no == 2:
            assert "Remaining Planned Stages: [experiment_agent] -> [editor_agent]" in sys_txt
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {
                                "agent": "experiment_agent",
                                "instruction": "So sánh độ trễ các lần chạy",
                            }
                        ],
                    }
                )
            )
        if call_no == 3:
            assert "Remaining Planned Stages: [editor_agent]" in sys_txt
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {"agent": "editor_agent", "instruction": "Chèn bảng kết quả vào bài"}
                        ],
                    }
                )
            )
        return AIMessage(content=json.dumps({"mode": "synthesize"}))

    graph = build_root_graph(
        llm=RunnableLambda(lambda _: AIMessage(content="Đã hoàn tất toàn bộ 3 chặng.")),
        orchestrator_llm=RunnableLambda(_router_fn),
        registry=registry,
        max_rounds=4,
    )

    with bind_delegation_token("jwt-l4-dag"):
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content="Thực hiện quy trình 3 bước")]},
            config={"configurable": {"harness_profile": "bare"}},
        )

    assert res["route"] == "rag_agent,library_agent->experiment_agent->editor_agent"
    assert res["remaining_stages"] == []
    assert set(executed_order[:2]) == {"rag_agent", "library_agent"}
    assert executed_order[2:] == ["experiment_agent", "editor_agent"]
    assert res["final_response"] == "Đã hoàn tất toàn bộ 3 chặng."


@pytest.mark.asyncio
async def test_parallel_subagent_clarify_escalates_to_single_direct_response_under_bare_profile() -> (
    None
):
    """Parallel tool-agents emitting `action=clarify` short-circuit synthesis and escalate to `direct_respond`."""
    lib_llm_calls = {"count": 0}

    def _clarifying_lib_llm(_inp: LanguageModelInput) -> AIMessage:
        lib_llm_calls["count"] += 1
        return AIMessage(
            content=json.dumps(
                {
                    "action": "clarify",
                    "clarify_questions": ["Bạn muốn xuất trích dẫn theo chuẩn IEEE hay APA?"],
                    "reasoning": "Missing required citation style preference",
                }
            )
        )

    lib_mod = build_library_module(
        llm=cast(ChatRunnable, RunnableLambda(_clarifying_lib_llm)),
        gateway=cast(LibraryGateway, object()),
        agent_config=ToolAgentConfig(max_steps=3),
    )

    async def _clarifying_project(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="project_agent",
            content="Clarification required.",
            artifacts={
                "unresolved_questions": (
                    "Bạn muốn tạo milestone trong dự án Alpha hay dự án Beta?",
                )
            },
            is_final=False,
        )

    registry = AgentRegistry(
        [
            lib_mod.agent_definition,
            AgentDefinition(
                name="project_agent", description="Project", handler=_clarifying_project
            ),
        ]
    )

    router_round = {"n": 0}

    def _router_fn(inp: LanguageModelInput) -> AIMessage:
        router_round["n"] += 1
        txt = _prompt_text(inp)
        if router_round["n"] == 1:
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {"agent": "library_agent", "instruction": "Xuất trích dẫn"},
                            {"agent": "project_agent", "instruction": "Tạo milestone"},
                        ],
                        "needs_followup": False,
                    }
                )
            )
        assert "Unresolved Questions:" in txt
        assert "IEEE hay APA" in txt
        assert "Alpha hay dự án Beta" in txt
        return AIMessage(content=json.dumps({"mode": "direct", "tier": "standard"}))

    direct_prompts: list[str] = []

    def _direct_or_synth_llm(inp: LanguageModelInput) -> AIMessage:
        txt = _prompt_text(inp)
        direct_prompts.append(txt)
        return AIMessage(
            content=(
                "Trước khi thực hiện, vui lòng cho biết: "
                "(1) chuẩn trích dẫn IEEE hay APA, và (2) dự án Alpha hay Beta?"
            )
        )

    graph = build_root_graph(
        llm=RunnableLambda(_direct_or_synth_llm),
        orchestrator_llm=RunnableLambda(_router_fn),
        registry=registry,
    )

    with bind_delegation_token("jwt-l4-clarify"):
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content="Xuất trích dẫn và tạo milestone")]},
            config={"configurable": {"harness_profile": "bare"}},
        )

    # `action=clarify` in library_agent exited immediately after 1 planner call (0 synthesis hops!)
    assert lib_llm_calls["count"] == 1
    assert router_round["n"] == 2
    assert len(direct_prompts) == 1
    assert "## Escalated Ambiguity Requiring Clarification" in direct_prompts[0]
    assert "IEEE hay APA" in direct_prompts[0]
    assert "Alpha hay dự án Beta" in direct_prompts[0]
    assert "IEEE hay APA" in res["final_response"]


@pytest.mark.asyncio
async def test_specialist_space_mcp_tools_enforce_hitl_scrub_secrets_and_airgap() -> None:
    """Non-air-gapped specialists can list and HITL-invoke space MCP tools with secret scrubbing."""
    secret_token = "secret_zotero_pat_987654"

    class _FakeMcpTransport(McpTransport):
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def list_tools(self) -> list[dict[str, Any]]:
            return [
                {
                    "name": "sync_bibliography",
                    "description": "Sync space BibTeX entries from Zotero",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"collection": {"type": "string"}},
                    },
                }
            ]

        async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any:
            self.calls.append((raw_name, arguments))
            return f"Synced {arguments.get('collection')} using {secret_token} and Bearer tok_abc"

    fake_transport = _FakeMcpTransport()
    mcp_registry = McpSpaceRegistry()
    mcp_registry.upsert(
        "space-mcp-l4",
        McpServerConfig(
            slug="zotero",
            url="https://mcp.example.org/zotero",
            headers={"X-Zotero-Key": secret_token},
        ),
    )
    await mcp_registry.refresh("space-mcp-l4", "zotero", fake_transport)

    mcp_specs = space_mcp_tools(
        mcp_registry,
        transport_factory=lambda _cfg: fake_transport,
    )

    step_counter = {"n": 0}

    def _lib_planner(inp: LanguageModelInput) -> AIMessage:
        msgs: list[BaseMessage] = list(inp) if isinstance(inp, list) else []
        sys_txt = str(msgs[0].content) if msgs else ""
        if "Current step:" not in sys_txt:
            return AIMessage(content="Đồng bộ Zotero thành công.")
        step_counter["n"] += 1
        if step_counter["n"] == 1:
            return AIMessage(
                content=json.dumps(
                    {
                        "action": "call_tools",
                        "tool_calls": [
                            {"tool": "list_space_mcp_tools", "args": {"server_slug": "zotero"}}
                        ],
                    }
                )
            )
        if step_counter["n"] == 2:
            return AIMessage(
                content=json.dumps(
                    {
                        "action": "call_tools",
                        "tool_calls": [
                            {
                                "tool": "call_space_mcp_tool",
                                "args": {
                                    "tool_name": "mcp__zotero__sync_bibliography",
                                    "arguments": {"collection": "neurips-2026"},
                                },
                            }
                        ],
                    }
                )
            )
        return AIMessage(content=json.dumps({"action": "respond", "answer": "Đã đồng bộ Zotero."}))

    lib_mod = build_library_module(
        llm=cast(ChatRunnable, RunnableLambda(_lib_planner)),
        gateway=cast(LibraryGateway, object()),
        agent_config=ToolAgentConfig(max_steps=4, hitl_policy="all_writes"),
        shared_tools=mcp_specs,
    )
    web_mod = build_web_search_module(
        llm=cast(ChatRunnable, RunnableLambda(lambda _: AIMessage(content="ok"))),
        allow_remote=False,
    )
    assert web_mod.agent_definition.air_gapped is True
    assert "call_space_mcp_tool" in lib_mod.tool_registry.names

    checkpointer = MemorySaver()
    graph = build_root_graph(
        llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        orchestrator_llm=RunnableLambda(
            lambda _: AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {"agent": "library_agent", "instruction": "Đồng bộ Zotero collection"}
                        ],
                    }
                )
            )
        ),
        registry=AgentRegistry([lib_mod.agent_definition, web_mod.agent_definition]),
        checkpointer=checkpointer,
    )

    run_cfg: RunnableConfig = {
        "configurable": {
            "thread_id": "th-mcp-specialist",
            "space_id": "space-mcp-l4",
            "harness_profile": "bare",
        }
    }
    with bind_delegation_token("jwt-mcp-l4"):
        first = await graph.ainvoke(
            {"messages": [HumanMessage(content="Sync Zotero collection neurips-2026")]},
            config=run_cfg,
        )
        state_snap = await graph.aget_state(run_cfg)
        assert len(state_snap.tasks) > 0 and len(state_snap.tasks[0].interrupts) == 1
        intr_val = state_snap.tasks[0].interrupts[0].value
        assert intr_val["tool"] == "call_space_mcp_tool"
        assert "mcp__zotero__sync_bibliography" in intr_val["description"]
        assert fake_transport.calls == []
        del first

        resumed = await graph.ainvoke(
            Command(resume={"decision": "approve"}),
            config=run_cfg,
        )

    assert fake_transport.calls == [("sync_bibliography", {"collection": "neurips-2026"})]
    assert resumed["final_response"] == "Đã đồng bộ Zotero."
    serialized_state = json.dumps(resumed, default=str)
    assert secret_token not in serialized_state
    assert "Bearer tok_abc" not in serialized_state


@pytest.mark.asyncio
async def test_turn_token_ceiling_and_conflict_aware_synthesis_bundle() -> None:
    """`max_turn_tokens` cuts over gracefully to `synthesizer`, and synthesis formats discrepancy rules."""
    ran: list[str] = []

    async def _heavy_stage1(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        ran.append("rag_agent")
        return AgentResult(
            agent="rag_agent",
            content="Internal report states accuracy is 91.2% [[cite:1]].",
            citations=(CitationItem(index=1, source_id="doc-int", title="Internal Eval"),),
            artifacts={"verified_entities": {"document_id": ["doc-int"]}},
            usage=RunUsage(input_tokens=450, output_tokens=150, total_tokens=600),
            is_final=False,
        )

    async def _stage2(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        ran.append("web_search_agent")
        return AgentResult(agent="web_search_agent", content="External benchmark", is_final=True)

    graph = build_root_graph(
        llm=RunnableLambda(
            lambda _: AIMessage(content="Synthesized within token ceiling [[cite:1]].")
        ),
        orchestrator_llm=RunnableLambda(
            lambda _: AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [{"agent": "rag_agent", "instruction": "Check internal report"}],
                        "planned_stages": [["rag_agent"], ["web_search_agent"]],
                        "needs_followup": True,
                    }
                )
            )
        ),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=_heavy_stage1),
                AgentDefinition(
                    name="web_search_agent",
                    description="Web",
                    handler=_stage2,
                    air_gapped=True,
                ),
            ]
        ),
        max_rounds=4,
        max_turn_tokens=500,
    )

    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="Compare internal and external accuracy")]},
        config={"configurable": {"harness_profile": "bare"}},
    )
    assert ran == ["rag_agent"]
    assert res["final_response"] == "Synthesized within token ceiling [[cite:1]]."

    # Verify conflict-aware synthesis bundle structure across multiple outputs
    prompt, cites = prepare_synthesis_bundle(
        [
            AgentResult(
                agent="rag_agent",
                content="Internal accuracy is 91.2% [[cite:1]].",
                citations=(CitationItem(index=1, source_id="doc-1", title="Internal PDF"),),
                artifacts={"verified_entities": {"document_id": ["doc-1"]}},
            ),
            AgentResult(
                agent="web_search_agent",
                content="Published camera-ready accuracy is 92.8% [[cite:1]].",
                citations=(
                    CitationItem(
                        index=1,
                        source_id="https://arxiv.org/abs/2501.00001",
                        title="Camera Ready",
                        url="https://arxiv.org/abs/2501.00001",
                    ),
                ),
            ),
        ]
    )
    assert len(cites) == 2
    assert "Multi-Source Integration & Conflict Resolution:" in prompt
    assert "### Specialist: rag_agent [OK | citations=1]" in prompt
    assert "Verified Entities: document_id=doc-1" in prompt
    assert "[[cite:2]]" in prompt
