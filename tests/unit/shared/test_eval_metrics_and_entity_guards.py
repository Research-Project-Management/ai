"""Unit tests for multi-trial evaluation metrics, structured handoffs, and entity provenance guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from ai.harness.blackboard import build_structured_handoff
from ai.orchestrator.governance.guards import GroundednessIntegrityGuard
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.hitl import resolve_hitl_policy
from ai.shared.contracts.interaction import TodoItem
from ai.shared.contracts.output import DraftOutput
from ai.shared.retrieval.ordering import edge_priority_reorder, filter_distractors, pack_evidence
from ai.shared.workflow.gate import extract_known_entity_ids, run_policy_gate


def test_pass_hat_k_and_convex_pareto_frontier() -> None:
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from evals.bench.metrics import (
        ParetoPoint,
        TrialRecord,
        convex_pareto_frontier,
        mean_ci95,
        pass_hat_k,
        summarize_eval_run,
    )

    # Exact combinatorial pass^k consistency
    assert pass_hat_k(3, 3, 3) == 1.0
    assert pass_hat_k(2, 3, 3) == 0.0
    assert pass_hat_k(2, 4, 2) == pytest.approx(1 / 6)

    # Upper-left convex cost-accuracy hull (drops dominated & concave points)
    points = [
        ParetoPoint("cheap", cost=0.27, accuracy=0.85),
        ParetoPoint("dominated", cost=0.63, accuracy=0.80),
        ParetoPoint("warming", cost=2.45, accuracy=0.932),
        ParetoPoint("lats", cost=134.5, accuracy=0.88),
    ]
    hull = convex_pareto_frontier(points)
    assert [p.label for p in hull] == ["cheap", "warming"]

    summary = summarize_eval_run(
        [
            TrialRecord("c1", "rag", True, latency_ms=10.0, input_tokens=100, output_tokens=20),
            TrialRecord("c1", "rag", True, latency_ms=20.0, input_tokens=100, output_tokens=20),
            TrialRecord(
                "c2",
                "rag",
                False,
                latency_ms=30.0,
                mast_codes=("FM-2.4", "FM-3.2"),
            ),
            TrialRecord("c2", "rag", True, latency_ms=40.0),
        ],
        k=2,
    )
    assert summary.pass_at_1 == 0.75
    assert summary.pass_hat_k == 0.5
    assert summary.pass_at_1_ci95[0] <= summary.pass_at_1 <= summary.pass_at_1_ci95[1]
    assert summary.pass_hat_k_ci95[0] <= summary.pass_hat_k <= summary.pass_hat_k_ci95[1]
    assert summary.p50_latency_ms == 20.0
    assert summary.p95_latency_ms == 40.0
    assert summary.max_latency_ms == 40.0
    assert summary.successful_trials == 3
    assert summary.cost_per_successful_task is None
    assert summary.mast_counts == {"FM-2.4": 1, "FM-3.2": 1}
    assert mean_ci95((1.0,)) == (1.0, 1.0)


def test_evaluation_reports_cost_per_successful_task() -> None:
    from evals.bench.metrics import TrialRecord, summarize_eval_run

    summary = summarize_eval_run(
        [
            TrialRecord("ok-1", "cost", True, usd_cost=0.004),
            TrialRecord("ok-2", "cost", True, usd_cost=0.006),
            TrialRecord("failed", "cost", False, usd_cost=0.002),
        ]
    )
    assert summary.total_usd_cost == pytest.approx(0.012)
    assert summary.successful_trials == 2
    assert summary.cost_per_successful_task == pytest.approx(0.006)


def test_distractor_gate_and_edge_priority_reordering() -> None:
    scored = [("p1", 0.90), ("p2", 0.80), ("p3", 0.70), ("p4", 0.60), ("p5", 0.50), ("weak", 0.20)]
    kept = filter_distractors(scored, score_fn=lambda x: x[1], min_score=0.1, relative_ratio=0.45)
    assert [x[0] for x in kept] == ["p1", "p2", "p3", "p4", "p5"]

    reordered = edge_priority_reorder([1, 2, 3, 4, 5, 6])
    assert reordered == (1, 3, 5, 6, 4, 2)

    packed, desc = pack_evidence(scored, score_fn=lambda x: x[1], min_score=0.1, max_items=4)
    assert [x[0] for x in desc] == ["p1", "p2", "p3", "p4"]
    assert [x[0] for x in packed] == ["p1", "p3", "p4", "p2"]

    kept_with_floor = filter_distractors(
        scored,
        score_fn=lambda x: x[1],
        min_score=0.1,
        relative_ratio=0.9,
        max_items=4,
        min_keep=3,
    )
    assert [x[0] for x in kept_with_floor] == ["p1", "p2", "p3"]


def test_evaluation_separates_provider_failures_from_mast_behavior() -> None:
    from evals.bench.metrics import TrialRecord, summarize_eval_run

    summary = summarize_eval_run(
        [
            TrialRecord("ok", "live", True),
            TrialRecord(
                "provider-error",
                "live",
                False,
                error="OpenAIConnectionError: Connection error",
                error_category="provider_failure",
            ),
        ]
    )
    assert summary.mast_counts == {}
    assert summary.error_category_counts == {"provider_failure": 1}
    assert summary.failure_class_counts == {"transient_infrastructure": 1}


def test_evaluation_classifies_business_and_permanent_failures() -> None:
    from evals.bench.metrics import TrialRecord, summarize_eval_run

    summary = summarize_eval_run(
        [
            TrialRecord("business", "offline", False),
            TrialRecord(
                "runtime",
                "offline",
                False,
                error="ValueError: malformed plan",
                error_category="runtime_failure",
            ),
        ]
    )
    assert summary.failure_class_counts == {
        "business_negative": 1,
        "permanent_execution": 1,
    }


def test_structured_handoff_preserves_verified_ids_and_findings() -> None:
    out = AgentResult(
        agent="rag_agent",
        content="Paper A reports 94.2% F1 on benchmark X.",
        citations=(CitationItem(source_id="doc-uuid-1", title="Paper A", page=3),),
        artifacts={"page_id": "page-99"},
    )
    handoff = build_structured_handoff([out])
    assert "[Prior Round Handoff]" in handoff
    assert "source_id=doc-uuid-1" in handoff
    assert "page_id=page-99" in handoff
    assert "94.2% F1" in handoff


def test_entity_id_guard_blocks_hallucinated_ids_and_allows_verified_ids() -> None:
    class _UpdateArgs(BaseModel):
        item_id: str
        title: str

    class _FakeSpec:
        name = "update_item"
        risk_tier = "safe_write"
        args_schema = _UpdateArgs

        def format_confirmation(self, args: dict[str, str]) -> str:
            return f"Update {args['item_id']}"

    known = extract_known_entity_ids([{"data": {"items": [{"id": "item-real-1"}]}}])
    assert "item-real-1" in known

    # Hallucinated ID is blocked before hitting backend or HITL
    res_bad = run_policy_gate(
        pending=[{"tool": "update_item", "args": {"item_id": "item-fake-999", "title": "X"}}],
        observations=[],
        get_spec=lambda _: _FakeSpec(),
        policy="destructive",
        step=1,
        id_prefix="lib",
        build_confirmation=lambda s, i, a: {"id": i},
        known_entity_ids=known,
    )
    assert res_bad["approved_calls"] == []
    assert "Unverified entity ID" in res_bad["observations"][0]["error"]

    # Verified ID passes cleanly under autonomous/destructive policy
    res_ok = run_policy_gate(
        pending=[{"tool": "update_item", "args": {"item_id": "item-real-1", "title": "X"}}],
        observations=[],
        get_spec=lambda _: _FakeSpec(),
        policy="destructive",
        step=1,
        id_prefix="lib",
        build_confirmation=lambda s, i, a: {"id": i},
        known_entity_ids=known,
        autonomy_level="autonomous",
    )
    assert len(res_ok["approved_calls"]) == 1


def test_configurable_autonomy_policy_is_monotonic_for_readonly() -> None:
    assert resolve_hitl_policy("readonly", "autonomous") == "readonly"
    assert resolve_hitl_policy("destructive", "supervised") == "all_writes"
    assert resolve_hitl_policy("all_writes", "autonomous") == "destructive"
    assert resolve_hitl_policy("destructive", "balanced") == "destructive"


@pytest.mark.asyncio
async def test_groundedness_integrity_guard_flags_low_evidence_and_incomplete_todos() -> None:
    guard = GroundednessIntegrityGuard()
    draft = DraftOutput(
        content="Draft answer",
        citations=(),
        artifacts={"low_evidence": True},
        agent_outputs=(
            AgentResult(agent="rag_agent", content="No info", artifacts={"low_evidence": True}),
        ),
    )
    state = {"todos": [TodoItem(content="Verify citations", status="in_progress")]}
    out = await guard.validate(draft, state, {})
    ver = out.artifacts["verification"]
    assert ver["grounded"] is False
    assert ver["low_evidence"] is True
    assert ver["incomplete_todos"] == 1


@pytest.mark.asyncio
async def test_mcp_registry_persists_across_replicas_via_base_store() -> None:
    from langgraph.store.memory import InMemoryStore

    from ai.shared.extensions.mcp import McpServerConfig, McpSpaceRegistry

    shared_store = InMemoryStore()
    worker_a = McpSpaceRegistry(store=shared_store)
    await worker_a.aupsert(
        "space-shared",
        McpServerConfig(slug="zotero", url="https://zotero.example.com/mcp"),
    )

    # Fresh worker B with empty local cache hydrates from shared BaseStore
    worker_b = McpSpaceRegistry(store=shared_store)
    servers = await worker_b.alist_servers("space-shared")
    assert len(servers) == 1
    assert servers[0].slug == "zotero"
    assert await worker_b.adelete("space-shared", "zotero") is True
    assert await worker_b.alist_servers("space-shared") == []


@pytest.mark.asyncio
async def test_few_shot_mast_judge_parses_failure_codes() -> None:
    from evals.live.mast_judge import audit_trace
    from langchain_core.messages import AIMessage

    class _FakeJudge:
        async def ainvoke(self, messages: list[object]) -> AIMessage:
            del messages
            return AIMessage(
                content=(
                    '{"task_completed": false, "failure_modes": ["FM-2.4", "FM-3.1"], '
                    '"summary": "Withheld ID and stopped early.", '
                    '"rationale": {"FM-2.4": "Missing page_id in handoff."}}'
                )
            )

    report = await audit_trace(_FakeJudge(), "sample trace")
    assert report.task_completed is False
    assert report.failure_modes == ("FM-2.4", "FM-3.1")
    assert "FM-2.4" in report.rationale
