"""Unit tests for 4-tier LLM role resolution and fast vs standard direct execution."""

from __future__ import annotations

from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr

from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.orchestrator.pipeline.planner.parser import parse_routing_decision
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState


class _StubChatModel:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[Any]] = []
        self.bound_tools: list[list[Any]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> _StubChatModel:
        del kwargs
        self.bound_tools.append(list(tools))
        return self

    async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
        del config
        self.calls.append(list(messages))
        return AIMessage(content=self.reply)


def test_llm_config_fast_role_inherits_router_and_scopes_reasoning_effort() -> None:
    cfg = LLMConfig(
        base_url="https://primary.example/v1",
        api_key=SecretStr("primary-key"),
        model="gemini-2.5-flash",
        utility_model="",
        utility_base_url="",
        utility_api_key=SecretStr(""),
        control_model="openai/gpt-oss-20b",
        control_base_url="https://api.groq.com/openai/v1",
        control_api_key=SecretStr("groq-key"),
        reasoning_effort="",
    )
    assert cfg.effective_utility_model == "openai/gpt-oss-20b"
    assert cfg.effective_base_url("utility") == "https://api.groq.com/openai/v1"
    assert cfg.role_api_key_pool("utility")[0].get_secret_value() == "groq-key"
    assert cfg.effective_reasoning_effort("control", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("utility", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("utility", "llama-3.3-70b-versatile") is None
    assert cfg.effective_reasoning_effort("response", "gemini-2.5-flash") is None

    explicit = LLMConfig(
        base_url="https://primary.example/v1",
        api_key=SecretStr("primary-key"),
        model="gemini-2.5-flash",
        control_model="openai/gpt-oss-20b",
        control_base_url="https://api.groq.com/openai/v1",
        control_api_key=SecretStr("groq-key"),
        utility_model="llama-3.3-70b-versatile",
        utility_base_url="https://fast.example/v1",
        utility_api_key=SecretStr("fast-key"),
    )
    assert explicit.effective_utility_model == "llama-3.3-70b-versatile"
    assert explicit.effective_base_url("utility") == "https://fast.example/v1"
    assert explicit.role_api_key_pool("utility")[0].get_secret_value() == "fast-key"


def test_parse_routing_decision_parses_fast_tier_only_for_direct() -> None:
    registry = AgentRegistry(
        [AgentDefinition(name="rag_agent", description="RAG", handler=lambda s, c: {})]
    )
    fast_direct = parse_routing_decision(
        '{"mode": "direct", "tier": "fast", "targets": [], "reasoning": "greeting"}',
        registry,
    )
    assert fast_direct.mode == "direct"
    assert fast_direct.response_tier == "fast"

    std_direct = parse_routing_decision(
        '{"mode": "direct", "tier": "standard", "targets": [], "reasoning": "drafting"}',
        registry,
    )
    assert std_direct.mode == "direct"
    assert std_direct.response_tier == "standard"

    delegated = parse_routing_decision(
        '{"mode": "delegate", "tier": "fast", "targets": [{"agent": "rag_agent", "instruction": "q"}]}',
        registry,
    )
    assert delegated.mode == "delegate"
    assert delegated.response_tier == "standard"


class _NullPlanner:
    async def plan(
        self, state: Any, registry: AgentRegistry, config: RunnableConfig
    ) -> tuple[RouteDecision, RunUsage]:
        del state, registry, config
        return RouteDecision(mode="direct"), RunUsage()


@pytest.mark.asyncio
async def test_direct_executor_uses_utility_llm_without_tools_for_fast_tier() -> None:
    primary = _StubChatModel("primary-reply")
    fast = _StubChatModel("fast-reply")
    nodes = RootGraphNodes(
        llm=cast(Any, primary),
        utility_llm=cast(Any, fast),
        registry=AgentRegistry(),
        planner=_NullPlanner(),
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        max_rounds=2,
    )
    state = cast(
        WorkflowState,
        {
            "messages": [HumanMessage(content="hi bro")],
            "routing_decision": RouteDecision(mode="direct", response_tier="fast"),
            "context": {},
        },
    )
    out = await nodes.direct_executor(state, {})
    assert out["final_response"] == "fast-reply"
    assert len(fast.calls) == 1
    assert fast.bound_tools == []
    assert primary.calls == []


@pytest.mark.asyncio
async def test_direct_executor_falls_back_to_primary_when_plan_or_preset_active() -> None:
    primary = _StubChatModel("primary-reply")
    fast = _StubChatModel("fast-reply")
    nodes = RootGraphNodes(
        llm=cast(Any, primary),
        utility_llm=cast(Any, fast),
        registry=AgentRegistry(),
        planner=_NullPlanner(),
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        max_rounds=2,
    )
    plan_state_turn = cast(
        WorkflowState,
        {
            "messages": [HumanMessage(content="hi")],
            "routing_decision": RouteDecision(mode="direct", response_tier="fast"),
            "plan_state": PlanState(active=True, entered=True),
            "context": {},
        },
    )
    out_plan = await nodes.direct_executor(plan_state_turn, {})
    assert out_plan["final_response"] == "primary-reply"
    assert fast.calls == []
    assert len(primary.calls) == 1
    assert len(primary.bound_tools) == 1

    preset_turn = cast(
        WorkflowState,
        {
            "messages": [HumanMessage(content="hi")],
            "routing_decision": RouteDecision(mode="direct", response_tier="fast"),
            "context": {"preset_id": "review"},
        },
    )
    out_preset = await nodes.direct_executor(preset_turn, {})
    assert out_preset["final_response"] == "primary-reply"
    assert fast.calls == []
    assert len(primary.calls) == 2
