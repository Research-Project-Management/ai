"""Unit tests for four-role LLM resolution and direct execution."""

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
        orchestrator_model="openai/gpt-oss-20b",
        orchestrator_base_url="https://api.groq.com/openai/v1",
        orchestrator_api_key=SecretStr("groq-key"),
        reasoning_effort="",
    )
    assert cfg.effective_orchestrator_model == "openai/gpt-oss-20b"
    assert cfg.effective_base_url("orchestrator") == "https://api.groq.com/openai/v1"
    assert cfg.role_api_key_pool("orchestrator")[0].get_secret_value() == "groq-key"
    assert cfg.effective_reasoning_effort("orchestrator", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("orchestrator", "llama-3.3-70b-versatile") is None
    assert cfg.effective_reasoning_effort("default", "gemini-2.5-flash") is None

    explicit = LLMConfig(
        base_url="https://primary.example/v1",
        api_key=SecretStr("primary-key"),
        model="gemini-2.5-flash",
        orchestrator_model="openai/gpt-oss-20b",
        orchestrator_base_url="https://api.groq.com/openai/v1",
        orchestrator_api_key=SecretStr("groq-key"),
    )
    assert explicit.effective_orchestrator_model == "openai/gpt-oss-20b"
    assert explicit.effective_base_url("orchestrator") == "https://api.groq.com/openai/v1"
    assert explicit.role_api_key_pool("orchestrator")[0].get_secret_value() == "groq-key"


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
async def test_direct_executor_uses_default_llm_without_tools_for_fast_tier() -> None:
    primary = _StubChatModel("primary-reply")
    fast = _StubChatModel("fast-reply")
    nodes = RootGraphNodes(
        llm=cast(Any, primary),
        default_llm=cast(Any, fast),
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
        default_llm=cast(Any, fast),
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
