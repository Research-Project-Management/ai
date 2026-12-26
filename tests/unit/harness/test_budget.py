"""Unit tests for deterministic harness token/USD cost tracking and budget governance."""

from __future__ import annotations

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.harness.budget.governor import BudgetPolicy, evaluate_budget
from ai.harness.budget.tracker import RunCostTracker, TokenUsage
from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState


def test_token_usage_validation_and_addition() -> None:
    first = TokenUsage(input_tokens=100, output_tokens=50, cost_usd=0.01)
    second = TokenUsage(input_tokens=200, output_tokens=150, cost_usd=0.025)
    combined = first + second
    assert combined.input_tokens == 300
    assert combined.output_tokens == 200
    assert combined.total_tokens == 500
    assert combined.cost_usd == pytest.approx(0.035)

    with pytest.raises(ValueError, match="non-negative"):
        TokenUsage(input_tokens=-1)
    with pytest.raises(ValueError, match="non-negative"):
        TokenUsage(output_tokens=-5)
    with pytest.raises(ValueError, match="non-negative"):
        TokenUsage(cost_usd=-0.001)


def test_run_cost_tracker_accumulates_per_agent_and_totals() -> None:
    tracker = RunCostTracker()
    tracker.record("rag_agent", TokenUsage(input_tokens=120, output_tokens=80, cost_usd=0.01))
    tracker.record("rag_agent", TokenUsage(input_tokens=80, output_tokens=20, cost_usd=0.005))
    tracker.record("editor_agent", TokenUsage(input_tokens=300, output_tokens=100, cost_usd=0.02))

    assert tracker.for_agent("rag_agent").total_tokens == 300
    assert tracker.for_agent("editor_agent").total_tokens == 400
    assert tracker.for_agent("missing_agent") == TokenUsage()
    assert tracker.total_input_tokens == 500
    assert tracker.total_output_tokens == 200
    assert tracker.total_tokens == 700
    assert tracker.total_cost_usd == pytest.approx(0.035)
    assert set(tracker.usage_by_agent()) == {"rag_agent", "editor_agent"}


def test_evaluate_budget_transitions_ok_warn_exceeded_for_tokens_and_usd() -> None:
    policy = BudgetPolicy(max_tokens=1000, max_cost_usd=1.0, warn_ratio=0.8)
    tracker = RunCostTracker()

    ok_decision = evaluate_budget(tracker, policy)
    assert ok_decision.status == "ok"
    assert ok_decision.allow_continue is True
    assert ok_decision.remaining_tokens == 1000
    assert ok_decision.remaining_cost_usd == pytest.approx(1.0)

    tracker.record("planner", TokenUsage(input_tokens=500, output_tokens=300, cost_usd=0.2))
    warn_tokens = evaluate_budget(tracker, policy)
    assert warn_tokens.status == "warn"
    assert warn_tokens.allow_continue is True
    assert "token usage near ceiling" in warn_tokens.reason
    assert warn_tokens.remaining_tokens == 200

    tracker.record("worker", TokenUsage(input_tokens=100, output_tokens=100, cost_usd=0.1))
    exceeded_tokens = evaluate_budget(tracker, policy)
    assert exceeded_tokens.status == "exceeded"
    assert exceeded_tokens.allow_continue is False
    assert exceeded_tokens.remaining_tokens == 0
    assert "token limit reached" in exceeded_tokens.reason

    usd_tracker = RunCostTracker()
    usd_tracker.record("planner", TokenUsage(input_tokens=10, output_tokens=10, cost_usd=0.85))
    warn_usd = evaluate_budget(usd_tracker, BudgetPolicy(max_cost_usd=1.0, warn_ratio=0.8))
    assert warn_usd.status == "warn"
    assert warn_usd.allow_continue is True
    assert "USD spend near ceiling" in warn_usd.reason

    usd_tracker.record("worker", TokenUsage(input_tokens=10, output_tokens=10, cost_usd=0.2))
    exceeded_usd = evaluate_budget(usd_tracker, BudgetPolicy(max_cost_usd=1.0, warn_ratio=0.8))
    assert exceeded_usd.status == "exceeded"
    assert exceeded_usd.allow_continue is False
    assert exceeded_usd.remaining_cost_usd == pytest.approx(0.0)
    assert "USD budget reached" in exceeded_usd.reason


def test_budget_policy_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        BudgetPolicy(max_tokens=0)
    with pytest.raises(ValueError, match="max_cost_usd"):
        BudgetPolicy(max_cost_usd=0.0)
    with pytest.raises(ValueError, match="warn_ratio"):
        BudgetPolicy(warn_ratio=0.0)
    with pytest.raises(ValueError, match="warn_ratio"):
        BudgetPolicy(warn_ratio=1.2)


def test_harness_check_run_budget_honors_policy_overrides_and_governor_flag() -> None:
    harness = MultiAgentHarness(budget_policy=BudgetPolicy(max_tokens=1000, warn_ratio=0.8))
    full_cfg: RunnableConfig = {"configurable": {"harness_profile": "full"}}
    no_gov_cfg: RunnableConfig = {"configurable": {"harness_profile": "without_governor"}}

    assert (
        harness.check_run_budget(
            RunUsage(input_tokens=300, output_tokens=200), config=full_cfg
        ).status
        == "ok"
    )

    warn = harness.check_run_budget(RunUsage(input_tokens=500, output_tokens=350), config=full_cfg)
    assert warn.status == "warn"
    assert warn.allow_continue is True

    exceeded = harness.check_run_budget(
        RunUsage(input_tokens=600, output_tokens=500), config=full_cfg
    )
    assert exceeded.status == "exceeded"
    assert exceeded.allow_continue is False

    dict_override_cfg: RunnableConfig = {
        "configurable": {
            "harness_profile": "full",
            "budget_policy": {"max_tokens": 500, "warn_ratio": 0.8},
        }
    }
    overridden = harness.check_run_budget(
        RunUsage(total_tokens=500),
        config=dict_override_cfg,
    )
    assert overridden.status == "exceeded"
    assert overridden.allow_continue is False

    bypassed = harness.check_run_budget(
        RunUsage(input_tokens=600, output_tokens=500),
        config=no_gov_cfg,
    )
    assert bypassed.status == "ok"
    assert bypassed.allow_continue is True


class _CountingPlanner(RoutePlanner):
    def __init__(self) -> None:
        self.calls = 0

    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        del state, registry, config
        self.calls += 1
        return (
            RouteDecision(
                mode="delegate",
                targets=(AgentTaskAssignment(agent=AgentName.RAG, instruction="Search"),),
                needs_followup=False,
            ),
            RunUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        )


@pytest.mark.asyncio
async def test_supervisor_short_circuits_with_zero_planner_calls_when_budget_exceeded() -> None:
    async def _noop_rag(state: WorkflowState, config: RunnableConfig) -> str:
        del state, config
        return "ok"

    def _fake_chat(inp: LanguageModelInput) -> AIMessage:
        del inp
        return AIMessage(content="ok")

    planner = _CountingPlanner()
    nodes = RootGraphNodes(
        default_llm=RunnableLambda(_fake_chat),
        registry=AgentRegistry(
            [AgentDefinition(name=AgentName.RAG, description="Workspace RAG", handler=_noop_rag)]
        ),
        planner=planner,
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        has_blocking_guards=False,
        max_rounds=3,
        harness=MultiAgentHarness(budget_policy=BudgetPolicy(max_tokens=500)),
    )

    direct_state: WorkflowState = {
        "messages": [HumanMessage(content="Search my docs")],
        "round_count": 0,
        "usage": RunUsage(input_tokens=300, output_tokens=200, total_tokens=500),
    }
    direct_out = await nodes.supervise(direct_state, {"configurable": {"harness_profile": "full"}})
    assert planner.calls == 0
    assert direct_out["routing_decision"].mode == "direct"
    assert "run budget exceeded" in direct_out["routing_decision"].reasoning
    assert direct_out["harness_telemetry"].llm_hops == 0
    assert direct_out["harness_telemetry"].pre_route_bypasses == 1

    synth_state: WorkflowState = {
        "messages": [HumanMessage(content="Continue researching")],
        "round_count": 1,
        "agent_outputs": [AgentResult(agent=AgentName.RAG, content="Partial findings")],
        "executed_rounds": ["rag_agent"],
        "usage": RunUsage(input_tokens=400, output_tokens=200, total_tokens=600),
    }
    synth_out = await nodes.supervise(synth_state, {"configurable": {"harness_profile": "full"}})
    assert planner.calls == 0
    assert synth_out["routing_decision"].mode == "synthesize"
    assert "run budget exceeded" in synth_out["routing_decision"].reasoning
    assert synth_out["harness_telemetry"].llm_hops == 0
    assert synth_out["harness_telemetry"].pre_route_bypasses == 1
