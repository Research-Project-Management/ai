"""Verification suite for Level 1, 2 & 3 post-completion agent resonance and lifecycle hooks."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import MemorySaver

from ai.agent_runtime.observations import harvest_tool_observations
from ai.harness.verification.contract import verify_turn_completion
from ai.orchestrator.context.history.post_turn import (
    invalidate_corpus_on_mutations,
    schedule_post_turn_compaction,
)
from ai.orchestrator.governance.control.round import should_reactively_replan
from ai.orchestrator.governance.guards import GroundednessIntegrityGuard
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.handoff.build import build_entries
from ai.orchestrator.pipeline.synthesizer.synthesis import (
    merge_specialist_artifacts,
    prepare_synthesis_bundle,
)
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.history.session import CompactionResult, SessionSummary
from ai.shared.contracts.output import DraftOutput
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.persistence.lease import MemoryLeaseStore
from ai.shared.resilience.mutations import (
    CompensatingTransport,
    MemoryJournal,
    MutationRecord,
    bind_turn_journal,
    build_revert_artifact,
    record_irreversible_mutation,
    record_turn_mutation,
    revert_turn_mutations,
)
from ai.shared.resilience.task_tracker import BackgroundTaskTracker


def test_level1_harvest_tool_observations_projects_ids_todos_and_all_failed() -> None:
    """Tool-batch harvester extracts nested entity IDs, todos, and 100%-error ambiguity signals."""
    observations: list[dict[str, Any]] = [
        {
            "tool": "add_paper",
            "status": "ok",
            "data": {"item": {"id": "lib-paper-99"}, "collection": {"id": "col-7"}},
        },
        {
            "tool": "create_work_item",
            "status": "ok",
            "data": {"work_item": {"id": "wi-42"}, "space_id": "proj-1"},
        },
        {
            "tool": "create_page",
            "status": "ok",
            "data": {"page": {"id": "page-88"}, "file": {"id": "file-12"}},
        },
        {
            "tool": "manage_protocols",
            "status": "ok",
            "data": {
                "protocol": {"id": "prot-3"},
                "sweep": {"id": "sw-5"},
                "artifact": {"id": "art-9"},
                "capsule": {"id": "cap-4"},
            },
        },
        {
            "tool": "todo_write",
            "status": "ok",
            "data": {
                "todos": [
                    {"id": "1", "content": "Import paper", "status": "completed"},
                    {"id": "2", "content": "Create protocol", "status": "in_progress"},
                ]
            },
        },
    ]
    harvest = harvest_tool_observations(observations)
    assert harvest.all_tools_failed is False
    assert harvest.verified_entities == {
        "item_id": ["lib-paper-99"],
        "collection_id": ["col-7"],
        "work_item_id": ["wi-42"],
        "space_id": ["proj-1"],
        "page_id": ["page-88"],
        "file_id": ["file-12"],
        "protocol_id": ["prot-3"],
        "sweep_id": ["sw-5"],
        "artifact_id": ["art-9"],
        "capsule_id": ["cap-4"],
    }
    assert len(harvest.todos) == 2

    # Verify Blackboard picks up list-valued verified_entities automatically
    out = AgentResult(
        agent="library_agent",
        content="Imported paper.",
        artifacts={"verified_entities": harvest.verified_entities},
    )
    entries = build_entries([out], round_index=1)
    assert entries[0].verified_ids["item_id"] == ("lib-paper-99",)
    assert entries[0].verified_ids["work_item_id"] == ("wi-42",)
    assert entries[0].verified_ids["page_id"] == ("page-88",)
    assert entries[0].verified_ids["protocol_id"] == ("prot-3",)

    # Verify 100%-failed ambiguity batch triggers ExecutionGovernor reactive replan
    failed_harvest = harvest_tool_observations(
        [
            {
                "tool": "manage_experiment",
                "status": "error",
                "error": "Ambiguous experiment 'Flash' matches: EXP-01, EXP-02. Specify exact ID.",
            }
        ]
    )
    assert failed_harvest.all_tools_failed is True
    assert len(failed_harvest.unresolved_questions) == 1
    failed_out = AgentResult(
        agent="experiment_agent",
        content="",
        artifacts={
            "all_tools_failed": failed_harvest.all_tools_failed,
            "unresolved_questions": failed_harvest.unresolved_questions,
        },
    )

    async def _noop_handler(state: Any, _config: Any) -> Any:
        return state

    reg = AgentRegistry(
        [
            AgentDefinition(name="experiment_agent", description="Exp", handler=_noop_handler),
            AgentDefinition(name="project_agent", description="Proj", handler=_noop_handler),
        ]
    )
    assert should_reactively_replan(
        prior_outputs=[failed_out],
        executed_rounds=["experiment_agent"],
        request_context={},
        registry=reg,
    )


@pytest.mark.asyncio
async def test_level1_merge_artifacts_clears_stale_low_evidence_and_concats_widgets() -> None:
    """Round-2 web fallback clears Round-1 RAG `low_evidence`, and multi-agent widgets union."""
    rag_abstained = AgentResult(
        agent="rag_agent",
        content="Not found in workspace.",
        artifacts={"abstained": True, "low_evidence": True, "steps": 1, "tool_calls_executed": 1},
    )
    web_rescued = AgentResult(
        agent="web_search_agent",
        content="Found benchmark result [[cite:1]].",
        citations=(
            CitationItem(
                source_id="https://arxiv.org/abs/2501.00001",
                title="Benchmark Paper",
                url="https://arxiv.org/abs/2501.00001",
            ),
        ),
        artifacts={"abstained": False, "steps": 2, "tool_calls_executed": 2},
    )
    merged = merge_specialist_artifacts([rag_abstained, web_rescued])
    assert merged["abstained"] is False
    assert merged["low_evidence"] is False
    assert merged["steps"] == 3
    assert merged["tool_calls_executed"] == 3

    draft = DraftOutput(
        content="Found benchmark [[cite:1]].",
        citations=web_rescued.citations,
        artifacts=merged,
        agent_outputs=(rag_abstained, web_rescued),
    )
    guarded = await GroundednessIntegrityGuard().validate(draft, {}, {})
    assert guarded.artifacts["verification"]["grounded"] is True
    assert guarded.artifacts["verification"]["low_evidence"] is False

    verdict = verify_turn_completion(
        draft,
        {"round_count": 2},
        registry=AgentRegistry(),
        max_rounds=3,
    )
    assert verdict.approved is True

    # Widget union across project_agent + experiment_agent + dynamic anonymization rule
    proj_out = AgentResult(
        agent="project_agent",
        content="Tasks ready.",
        artifacts={"widgets": [{"type": "kanban", "title": "Tasks"}]},
    )
    exp_out = AgentResult(
        agent="experiment_agent",
        content="Runs compared.",
        artifacts={"widgets": [{"type": "metrics", "title": "Welford"}]},
    )
    w_merged = merge_specialist_artifacts([proj_out, exp_out])
    assert len(w_merged["widgets"]) == 2
    synth_prompt, _ = prepare_synthesis_bundle([proj_out, exp_out])
    assert "`experiment_agent`" in synth_prompt


@pytest.mark.asyncio
async def test_level2_cross_turn_entity_ledger_persists_to_turn2_and_respects_airgap() -> None:
    """Turn-1 verified entities & LaTeX assets survive into Turn-2 while scrubbing air-gapped web."""
    received_instructions: dict[str, str] = {}

    async def _exp_worker(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="experiment_agent",
            content="Exported Welford table.",
            artifacts={
                "experiment_id": "exp-42",
                "run_id": "run-99",
                "verified_entities": {"protocol_id": ["prot-7"]},
                "exported_assets": [
                    {
                        "kind": "latex_table",
                        "label": "tab:main",
                        "payload": {"latex": "\\begin{tabular}{lc}FA3 & 94.1\\end{tabular}"},
                    }
                ],
            },
            is_final=True,
        )

    async def _editor_worker(state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        received_instructions["editor"] = str(getattr(state.get("handoff"), "output", "") or "")
        return AgentResult(
            agent="editor_agent", content="Inserted table into main.tex.", is_final=True
        )

    async def _web_worker(state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        received_instructions["web"] = str(getattr(state.get("handoff"), "output", "") or "")
        return AgentResult(
            agent="web_search_agent", content="Public baseline is 91.0.", is_final=True
        )

    router_steps = [
        json.dumps(
            {
                "mode": "agent",
                "targets": [{"agent": "experiment_agent", "instruction": "Export table"}],
                "needs_followup": False,
            }
        ),
        json.dumps(
            {
                "mode": "agent",
                "targets": [
                    {"agent": "editor_agent", "instruction": "Insert that table"},
                    {"agent": "web_search_agent", "instruction": "Check public SOTA"},
                ],
                "needs_followup": False,
            }
        ),
    ]
    r_idx = {"n": 0}

    def _router(_inp: LanguageModelInput) -> AIMessage:
        out = router_steps[min(r_idx["n"], len(router_steps) - 1)]
        r_idx["n"] += 1
        return AIMessage(content=out)

    graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Synthesized turn.")),
        orchestrator_llm=RunnableLambda(_router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="experiment_agent", description="Exp", handler=_exp_worker),
                AgentDefinition(name="editor_agent", description="Editor", handler=_editor_worker),
                AgentDefinition(
                    name="web_search_agent",
                    description="Web",
                    handler=_web_worker,
                    air_gapped=True,
                ),
            ]
        ),
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {
        "configurable": {
            "thread_id": "th-cross-turn-1",
            "space_id": "sp-1",
            "space_type": "personal",
        }
    }
    with bind_delegation_token("jwt-ok"):
        turn1 = await graph.ainvoke(
            {"messages": [HumanMessage(content="Xuất bảng kết quả thực nghiệm")]},
            config=cfg,
        )
        assert len(turn1["entity_ledger"]) == 1

        _ = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Chèn bảng vừa xuất và đối chiếu SOTA ngoài web")],
                "context": {"space_id": "sp-1", "space_type": "personal", "search_mode": "hybrid"},
            },
            config=cfg,
        )

    # Turn 2 `editor_agent` received Turn 1's entity IDs AND exported LaTeX snippet!
    assert "[Prior Turn Entity Ledger]" in received_instructions["editor"]
    assert "experiment_id=exp-42" in received_instructions["editor"]
    assert "protocol_id=prot-7" in received_instructions["editor"]
    assert "\\begin{tabular}" in received_instructions["editor"]

    # Air-gapped `web_search_agent` received ZERO private workspace entities or LaTeX snippets!
    assert "exp-42" not in received_instructions["web"]
    assert "\\begin{tabular}" not in received_instructions["web"]


@pytest.mark.asyncio
async def test_level2_post_turn_corpus_invalidation_and_background_compaction() -> None:
    """Post-turn hooks bump RAG corpus epoch on Library/Editor writes and compact under lease."""

    class _FakeRedis:
        def __init__(self) -> None:
            self.counters: dict[str, int] = {}

        async def incr(self, key: str) -> int:
            self.counters[key] = self.counters.get(key, 0) + 1
            return self.counters[key]

    fake_redis = _FakeRedis()
    journal = MemoryJournal()

    # Project-only write does NOT invalidate RAG corpus cache
    journal.record(
        "sp-1",
        "trace-proj",
        MutationRecord(
            tool="create_work_item",
            entity_type="work_item",
            entity_id="wi-1",
            agent="project",
            undo_method="DELETE",
            undo_path="/api/v1/projects/p1/work-items/wi-1",
        ),
    )
    assert (
        await invalidate_corpus_on_mutations(
            fake_redis, journal, space_id="sp-1", trace_id="trace-proj"
        )
        is False
    )
    assert fake_redis.counters == {}

    # Library write DOES invalidate RAG corpus cache immediately
    journal.record(
        "sp-1",
        "trace-lib",
        MutationRecord(
            tool="add_paper",
            entity_type="library_item",
            entity_id="lib-1",
            agent="library",
            undo_method="DELETE",
            undo_path="/api/v1/spaces/sp-1/library/items/lib-1",
        ),
    )
    assert (
        await invalidate_corpus_on_mutations(
            fake_redis, journal, space_id="sp-1", trace_id="trace-lib"
        )
        is True
    )
    assert fake_redis.counters["ai:rag:corpus_ver:sp-1"] == 1

    # Background compaction persists SessionSummary onto checkpoint under ThreadLease
    class _StubCompactor:
        async def compact(self, messages: Any, **_kwargs: Any) -> CompactionResult:
            return CompactionResult(
                summary=SessionSummary(text=f"Compacted {len(messages)} msgs", compacted_count=1),
                reason="post_turn",
                compacted=True,
            )

    graph = build_root_graph(
        registry=AgentRegistry(),
        default_llm=RunnableLambda(lambda _: AIMessage(content="Hello!")),
        checkpointer=MemorySaver(),
    )
    run_cfg: RunnableConfig = {
        "configurable": {
            "thread_id": "th-bg-compact",
            "space_id": "sp-1",
            "space_type": "personal",
        }
    }
    await graph.ainvoke({"messages": [HumanMessage(content="Turn 1")]}, config=run_cfg)

    tracker = BackgroundTaskTracker()
    leases = MemoryLeaseStore()
    schedule_post_turn_compaction(
        tasks=tracker,
        compactor=_StubCompactor(),
        graph=graph,
        run_config=run_cfg,
        thread_leases=leases,
        space_id="sp-1",
        chat_id="th-bg-compact",
    )
    await asyncio.sleep(0.05)
    saved = await graph.aget_state(run_cfg)
    assert isinstance(saved.values.get("session_summary"), SessionSummary)
    assert saved.values["session_summary"].text == "Compacted 2 msgs"


@pytest.mark.asyncio
async def test_level3_partial_commit_and_irreversible_mutation_saga_transparency() -> None:
    """`revertible_turn` distinguishes reversible vs irreversible ops and flags partial failures."""
    journal = MemoryJournal()
    with bind_turn_journal(journal, space_id="sp-1", trace_id="trace-mixed"):
        record_turn_mutation(
            MutationRecord(
                tool="manage_experiment",
                entity_type="experiment",
                entity_id="exp-55",
                label="Created EXP-55",
                agent="experiment",
                undo_method="DELETE",
                undo_path="/api/v1/spaces/sp-1/experiments/exp-55",
            )
        )
        record_irreversible_mutation(
            tool="govern_run_lifecycle",
            entity_type="experiment_run",
            entity_id="run-55",
            label="Froze run-55",
            agent="experiment",
        )

    turn_arts = {
        "transaction_status": {
            "partial_failure": True,
            "succeeded_agents": ["experiment_agent"],
            "failed_agents": ["editor_agent"],
        }
    }
    rev_art = build_revert_artifact(
        journal, space_id="sp-1", trace_id="trace-mixed", turn_artifacts=turn_arts
    )
    assert rev_art is not None
    assert rev_art["count"] == 2
    assert rev_art["reversible_count"] == 1
    assert rev_art["irreversible_count"] == 1
    assert rev_art["fully_reversible"] is False
    assert rev_art["partial_commit"] is True
    assert rev_art["failed_agents"] == ["editor_agent"]

    http_calls: list[tuple[str, str]] = []

    class _FakeTransport(CompensatingTransport):
        async def request(
            self, method: str, path: str, *, json_body: dict[str, Any] | None = None
        ) -> Any:
            del json_body
            http_calls.append((method, path))
            return {"ok": True}

    results = await revert_turn_mutations(
        journal, space_id="sp-1", trace_id="trace-mixed", transport=_FakeTransport()
    )
    assert [r.status for r in results] == ["irreversible", "reverted"]
    # Only the reversible mutation triggered an HTTP compensation request
    assert http_calls == [("DELETE", "/api/v1/spaces/sp-1/experiments/exp-55")]
    # Irreversible audit entry remains preserved in journal
    remaining = journal.list_mutations("sp-1", "trace-mixed")
    assert len(remaining) == 1
    assert remaining[0].reversible is False
