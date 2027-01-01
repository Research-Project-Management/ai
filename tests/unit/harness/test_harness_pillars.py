"""Unit tests for Multi-Agent Harness capabilities and dynamic sharded parallel fan-out."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import BaseModel

from ai.agent_runtime.workflow.gate import run_policy_gate
from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.pipeline.supervisor.parse import parse_routing_decision
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.hooks import HookContext
from ai.shared.contracts.output import DraftOutput
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.resilience.spill import SpillConfig, spill_hook


class _MemSpillStore:
    """In-memory SpillStore stub for deterministic unit testing."""

    def __init__(self) -> None:
        self.saved: dict[str, str] = {}

    async def save_text(self, *, space_id: str, tool: str, text: str) -> str:
        sid = f"{space_id}:{tool}:{len(self.saved) + 1}"
        self.saved[sid] = text
        return sid

    async def read_slice(
        self,
        *,
        space_id: str,
        spill_id: str,
        offset: int = 0,
        limit: int = 4000,
    ) -> str | None:
        del space_id
        raw = self.saved.get(spill_id)
        return raw[offset : offset + limit] if raw is not None else None


def test_harness_profile_presets_and_config_resolution() -> None:
    presets = HarnessProfile.named_presets()
    assert set(presets.keys()) == {
        "full",
        "bare",
        "without_blackboard",
        "without_provenance",
        "without_airgap",
        "without_governor",
        "without_verifier",
    }
    assert presets["full"].enabled_pillars == (
        "handoff_blackboard",
        "provenance_gate",
        "scope_airgap",
        "execution_governor",
        "completion_verifier",
    )
    assert presets["bare"].enabled_pillars == ()

    without_prov = HarnessProfile.ablate("provenance_gate")
    assert without_prov.name == "without_provenance"
    assert not without_prov.provenance_gate
    assert without_prov.handoff_blackboard and without_prov.completion_verifier

    from_str = HarnessProfile.from_config({"configurable": {"harness_profile": "without_airgap"}})
    assert from_str == presets["without_airgap"]

    from_dict = HarnessProfile.from_config(
        {"configurable": {"harness_profile": {"name": "custom", "handoff_blackboard": False}}}
    )
    assert from_dict.name == "custom"
    assert not from_dict.handoff_blackboard
    assert from_dict.provenance_gate


@pytest.mark.asyncio
async def test_dynamic_sharded_parallel_fanout_for_same_specialist() -> None:
    """Orchestrator supports sharding one specialist into multiple concurrent slices."""
    raw_plan = json.dumps(
        {
            "mode": "agent",
            "targets": [
                {
                    "agent": "rag_agent",
                    "instruction": "Analyze baseline paper",
                    "source_ids": ["src-a"],
                },
                {
                    "agent": "rag_agent",
                    "instruction": "Analyze comparison paper",
                    "source_ids": ["src-b"],
                },
            ],
            "needs_followup": False,
        }
    )
    seen_slices: list[tuple[str, tuple[str, ...]]] = []

    async def rag_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        tid = str(state.get("active_task_id") or "")
        sids = tuple(state.get("active_source_ids") or ())
        seen_slices.append((tid, sids))
        return AgentResult(
            agent="rag_agent",
            task_id=tid,
            content=f"Findings for {tid} ({','.join(sids)})",
            citations=(CitationItem(source_id=sids[0], title=f"Doc {sids[0]}"),),
            is_final=True,
        )

    registry = AgentRegistry(
        [AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler)]
    )
    decision = parse_routing_decision(raw_plan, registry)
    assert len(decision.targets) == 2
    assert decision.targets[0].task_id == "rag_agent#1"
    assert decision.targets[1].task_id == "rag_agent#2"
    assert decision.targets[0].source_ids == ("src-a",)
    assert decision.targets[1].source_ids == ("src-b",)

    c1, c2 = "[[cite:1]]", "[[cite:2]]"
    graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content=f"Comparison complete {c1} {c2}.")),
        orchestrator_llm=RunnableLambda(lambda _: AIMessage(content=raw_plan)),
        registry=registry,
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="Compare both papers")]})
    assert sorted(seen_slices) == [("rag_agent#1", ("src-a",)), ("rag_agent#2", ("src-b",))]
    assert len(result["agent_outputs"]) == 2
    assert len(result["citations"]) == 2


@pytest.mark.asyncio
async def test_blackboard_preserves_verified_ids_when_enabled_vs_ablated() -> None:
    """Blackboard projects verified UUIDs and peer findings across rounds unless disabled."""
    editor_instructions: dict[str, str] = {}
    peer_counts: dict[str, int] = {}

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="Extracted key theorem and target page reference.",
            citations=(CitationItem(source_id="src-uuid-7", title="Theorem Paper"),),
            artifacts={"page_id": "page-uuid-42"},
            is_final=True,
        )

    async def editor_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        profile_obj = state.get("harness_profile")
        pname = profile_obj.name if isinstance(profile_obj, HarnessProfile) else "unknown"
        editor_instructions[pname] = str(getattr(state.get("handoff"), "output", "") or "")
        peer_counts[pname] = int("page_id=page-uuid-42" in editor_instructions[pname])
        return AgentResult(agent="editor_agent", content="Updated target page.", is_final=True)

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Find theorem"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "editor_agent", "instruction": "Write theorem into page"}],
            "needs_followup": False,
        },
    ]

    for profile_name in ("full", "without_blackboard"):
        idx = {"n": 0}

        def _router(_inp: LanguageModelInput, _idx: dict[str, int] = idx) -> AIMessage:
            cur = min(_idx["n"], len(plans) - 1)
            _idx["n"] += 1
            return AIMessage(content=json.dumps(plans[cur]))

        graph = build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="Done.")),
            orchestrator_llm=RunnableLambda(_router),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                    AgentDefinition(
                        name="editor_agent", description="Editor", handler=editor_handler
                    ),
                ]
            ),
        )
        with bind_delegation_token("test-jwt"):
            await graph.ainvoke(
                {"messages": [HumanMessage(content="Find theorem and write it into the page")]},
                config={"configurable": {"harness_profile": profile_name}},
            )

    assert "page_id=page-uuid-42" in editor_instructions["full"]
    assert "source_id=src-uuid-7" in editor_instructions["full"]
    assert peer_counts["full"] == 1

    assert "page_id=page-uuid-42" not in editor_instructions["without_blackboard"]
    assert peer_counts["without_blackboard"] == 0


def test_provenance_gate_blocks_phantom_citations_and_hallucinated_entity_ids() -> None:
    """Provenance gate strips out-of-range citation tags and blocks unverified write UUIDs."""
    harness = MultiAgentHarness()
    bad_tag = "[[cite:99]]"
    valid_tag = "[[cite:1]]"
    draft = DraftOutput(
        content=f"Grounded claim {valid_tag} and phantom claim {bad_tag}.",
        citations=(CitationItem(source_id="doc-1", title="Grounded"),),
    )

    clean_full, _, stripped_full = harness.guard_and_verify_output(
        draft,
        {},
        registry=AgentRegistry(),
        max_rounds=3,
        config={"configurable": {"harness_profile": "full"}},
    )
    assert stripped_full == 1
    assert valid_tag in clean_full.content
    assert bad_tag not in clean_full.content

    untouched_ablated, _, stripped_ablated = harness.guard_and_verify_output(
        draft,
        {},
        registry=AgentRegistry(),
        max_rounds=3,
        config={"configurable": {"harness_profile": "without_provenance"}},
    )
    assert stripped_ablated == 0
    assert bad_tag in untouched_ablated.content

    class _WriteArgs(BaseModel):
        item_id: str
        title: str

    class _FakeSpec:
        name = "update_work_item"
        risk_tier = "safe_write"
        args_schema = _WriteArgs

        def format_confirmation(self, args: dict[str, str]) -> str:
            return f"Update {args['item_id']}"

    blocked = run_policy_gate(
        pending=[
            {
                "tool": "update_work_item",
                "args": {"item_id": "hallucinated-uuid", "title": "Fix bug"},
            }
        ],
        observations=[],
        get_spec=lambda _: _FakeSpec(),
        policy="destructive",
        step=1,
        id_prefix="proj",
        build_confirmation=lambda _s, i, _a: {"id": i},
        known_entity_ids=frozenset({"verified-uuid-1"}),
        config={"configurable": {"harness_profile": "full"}},
    )
    assert blocked["approved_calls"] == []
    assert "Unverified entity ID" in blocked["observations"][0]["error"]

    allowed_when_ablated = run_policy_gate(
        pending=[
            {
                "tool": "update_work_item",
                "args": {"item_id": "hallucinated-uuid", "title": "Fix bug"},
            }
        ],
        observations=[],
        get_spec=lambda _: _FakeSpec(),
        policy="destructive",
        step=1,
        id_prefix="proj",
        build_confirmation=lambda _s, i, _a: {"id": i},
        known_entity_ids=frozenset({"verified-uuid-1"}),
        config={"configurable": {"harness_profile": "without_provenance"}},
    )
    assert len(allowed_when_ablated["approved_calls"]) == 1


@pytest.mark.asyncio
async def test_scope_airgap_scrubs_private_context_for_web_specialist() -> None:
    """Scope & Air-Gap strips workspace-private payloads before invoking external web specialists."""
    seen_web_ctx: dict[str, dict[str, Any]] = {}
    seen_web_inst: dict[str, str] = {}
    seen_web_outputs: dict[str, str] = {}

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="CONFIDENTIAL_INTERNAL_ROADMAP_TOKEN",
            artifacts={"page_id": "secret-page-1"},
            is_final=True,
        )

    async def web_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        prof = state.get("harness_profile")
        pname = prof.name if isinstance(prof, HarnessProfile) else "unknown"
        seen_web_ctx[pname] = dict(state.get("context") or {})
        seen_web_inst[pname] = str(getattr(state.get("handoff"), "output", "") or "")
        seen_web_outputs[pname] = " ".join(
            str(output.content) for output in (state.get("agent_outputs") or ())
        )
        return AgentResult(
            agent="web_search_agent", content="Public benchmark result.", is_final=True
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Read private roadmap"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "web_search_agent", "instruction": "Search public baseline"}],
            "needs_followup": False,
        },
    ]

    for pname in ("full", "without_airgap"):
        idx = {"n": 0}

        def _router(_inp: LanguageModelInput, _idx: dict[str, int] = idx) -> AIMessage:
            cur = min(_idx["n"], len(plans) - 1)
            _idx["n"] += 1
            return AIMessage(content=json.dumps(plans[cur]))

        graph = build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="Combined summary.")),
            orchestrator_llm=RunnableLambda(_router),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                    AgentDefinition(
                        name="web_search_agent",
                        description="Web",
                        handler=web_handler,
                        air_gapped=True,
                    ),
                ]
            ),
        )
        await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Compare roadmap with public baseline")],
                "context": {
                    "space_id": "sp-1",
                    "space_type": "project",
                    "search_mode": "hybrid",
                    "file_content": "TOP_SECRET_LATEX_DRAFT",
                    "attached_sources": [{"id": "priv-doc-1"}],
                },
            },
            config={"configurable": {"harness_profile": pname}},
        )

    assert "file_content" not in seen_web_ctx["full"]
    assert "attached_sources" not in seen_web_ctx["full"]
    assert "CONFIDENTIAL_INTERNAL_ROADMAP_TOKEN" not in seen_web_inst["full"]
    assert "CONFIDENTIAL_INTERNAL_ROADMAP_TOKEN" not in seen_web_outputs["full"]

    assert "file_content" not in seen_web_ctx["without_airgap"]
    assert "attached_sources" not in seen_web_ctx["without_airgap"]
    assert "CONFIDENTIAL_INTERNAL_ROADMAP_TOKEN" in seen_web_outputs["without_airgap"]
    assert "CONFIDENTIAL_INTERNAL_ROADMAP_TOKEN" in seen_web_inst["without_airgap"]


@pytest.mark.asyncio
async def test_execution_governor_controls_spill_and_reactive_recovery() -> None:
    """Execution governor manages oversized tool spilling and reactive Round-1 failure recovery."""
    huge_payload = "A" * 16_000
    store = _MemSpillStore()
    hook = spill_hook(
        store,
        config=SpillConfig(threshold_chars=4_000, head_chars=500, tail_chars=300),
    )

    ctx_full = HookContext(
        tool="read_doc",
        args={},
        result=huge_payload,
        observation={"data": huge_payload},
        prior_observations=(),
        config={"configurable": {"space_id": "sp-1", "space_type": "project", "harness_profile": "full"}},
    )
    patch_full = await hook(ctx_full)
    assert patch_full is not None and patch_full.observation is not None
    assert len(str(patch_full.observation["data"])) < len(huge_payload)

    ctx_ablated = HookContext(
        tool="read_doc",
        args={},
        result=huge_payload,
        observation={"data": huge_payload},
        prior_observations=(),
        config={"configurable": {"space_id": "sp-1", "space_type": "project", "harness_profile": "without_governor"}},
    )
    patch_ablated = await hook(ctx_ablated)
    assert patch_ablated is None

    async def _run_recovery_under(profile_name: str) -> int:
        calls = {"n": 0}

        async def flaky_rag(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="",
                status="error",
                stop_reason="timed_out",
                error="Timeout",
            )

        async def fallback_lib(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="library_agent", content="Listed workspace papers.", is_final=True
            )

        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "rag_agent", "instruction": "Query timed-out index"}],
                "needs_followup": False,
            },
            {
                "mode": "agent",
                "targets": [{"agent": "library_agent", "instruction": "Fallback metadata list"}],
                "needs_followup": False,
            },
        ]

        def _router(_inp: LanguageModelInput) -> AIMessage:
            cur = min(calls["n"], len(plans) - 1)
            calls["n"] += 1
            return AIMessage(content=json.dumps(plans[cur]))

        graph = build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="Recovered response.")),
            orchestrator_llm=RunnableLambda(_router),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=flaky_rag),
                    AgentDefinition(
                        name="library_agent", description="Library", handler=fallback_lib
                    ),
                ]
            ),
        )
        with bind_delegation_token("test-jwt"):
            res = await graph.ainvoke(
                {"messages": [HumanMessage(content="Find workspace papers")]},
                config={"configurable": {"harness_profile": profile_name}},
            )
        return int(res["round_count"])

    assert await _run_recovery_under("full") == 2
    assert await _run_recovery_under("without_governor") == 1


@pytest.mark.asyncio
async def test_completion_verifier_catches_unexecuted_planned_specialist_and_replans() -> None:
    """Completion verifier detects unexecuted specialists in `plan_summary` and triggers replan."""

    async def _run_planned_pipeline_under(profile_name: str) -> tuple[list[str], list[str], int]:
        executed: list[str] = []
        seen_feedback: list[str] = []
        step = {"n": 0}
        cite1 = "[[cite:1]]"

        async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            executed.append("rag_agent")
            return AgentResult(
                agent="rag_agent",
                content="Summarized architecture paper findings.",
                citations=(CitationItem(source_id="doc-1", title="Arch Paper"),),
                is_final=True,
            )

        async def project_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            executed.append("project_agent")
            return AgentResult(
                agent="project_agent",
                content="Created work item WI-101.",
                artifacts={"work_item_id": "wi-101"},
                is_final=True,
            )

        def _router(inp: LanguageModelInput) -> AIMessage:
            prompt_text = str(inp)
            if "Verification Feedback" in prompt_text:
                seen_feedback.append(prompt_text)
            cur = step["n"]
            step["n"] += 1
            if cur == 0:
                return AIMessage(
                    content=json.dumps(
                        {
                            "mode": "agent",
                            "targets": [{"agent": "rag_agent", "instruction": "Summarize paper"}],
                            "plan_summary": "1) rag_agent -> 2) project_agent",
                            "needs_followup": False,
                        }
                    )
                )
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": "project_agent", "instruction": "Create follow-up task"}
                        ],
                        "plan_summary": "1) rag_agent -> 2) project_agent",
                        "needs_followup": False,
                    }
                )
            )

        graph = build_root_graph(
            default_llm=RunnableLambda(
                lambda _: AIMessage(content=f"Summary {cite1} and task created.")
            ),
            orchestrator_llm=RunnableLambda(_router),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                    AgentDefinition(
                        name="project_agent", description="Project", handler=project_handler
                    ),
                ]
            ),
        )
        with bind_delegation_token("test-jwt"):
            res = await graph.ainvoke(
                {
                    "messages": [
                        HumanMessage(
                            content="Summarize the attached paper and create a follow-up work item"
                        )
                    ]
                },
                config={"configurable": {"harness_profile": profile_name}},
            )
        return executed, seen_feedback, int(res["verification_retries"])

    exec_full, fb_full, retries_full = await _run_planned_pipeline_under("full")
    exec_ablated, fb_ablated, retries_ablated = await _run_planned_pipeline_under(
        "without_verifier"
    )

    assert len(fb_full) == 1
    assert retries_full == 1
    assert exec_full == ["rag_agent", "project_agent"]

    assert fb_ablated == []
    assert retries_ablated == 0
    assert exec_ablated == ["rag_agent"]
