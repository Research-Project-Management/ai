"""Unit tests for 4-tier LLM role resolution and fast vs standard direct execution."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr

from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.nodes.root import RootGraphNodes
from ai.orchestrator.planning.planner import parse_routing_decision
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.agent_spec import AgentSpec, RoutingDecision
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.orchestration import AgentRegistry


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
        fast_model="",
        fast_base_url="",
        fast_api_key=SecretStr(""),
        router_model="openai/gpt-oss-20b",
        router_base_url="https://api.groq.com/openai/v1",
        router_api_key=SecretStr("groq-key"),
        reasoning_effort="",
    )
    assert cfg.effective_fast_model == "openai/gpt-oss-20b"
    assert cfg.effective_base_url("fast") == "https://api.groq.com/openai/v1"
    assert cfg.role_api_key_pool("fast")[0].get_secret_value() == "groq-key"
    assert cfg.effective_reasoning_effort("router", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("fast", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("fast", "llama-3.3-70b-versatile") is None
    assert cfg.effective_reasoning_effort("default", "gemini-2.5-flash") is None

    explicit = LLMConfig(
        base_url="https://primary.example/v1",
        api_key=SecretStr("primary-key"),
        model="gemini-2.5-flash",
        router_model="openai/gpt-oss-20b",
        router_base_url="https://api.groq.com/openai/v1",
        router_api_key=SecretStr("groq-key"),
        fast_model="llama-3.3-70b-versatile",
        fast_base_url="https://fast.example/v1",
        fast_api_key=SecretStr("fast-key"),
    )
    assert explicit.effective_fast_model == "llama-3.3-70b-versatile"
    assert explicit.effective_base_url("fast") == "https://fast.example/v1"
    assert explicit.role_api_key_pool("fast")[0].get_secret_value() == "fast-key"


def test_parse_routing_decision_parses_fast_tier_only_for_direct() -> None:
    registry = AgentRegistry(
        [AgentSpec(name="rag_agent", description="RAG", handler=lambda s, c: {})]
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


@pytest.mark.asyncio
async def test_direct_respond_uses_fast_llm_without_tools_for_fast_tier() -> None:
    primary = _StubChatModel("primary-reply")
    fast = _StubChatModel("fast-reply")
    nodes = RootGraphNodes(
        llm=primary,  # type: ignore[arg-type]
        fast_llm=fast,  # type: ignore[arg-type]
        registry=AgentRegistry(),
        planner=None,  # type: ignore[arg-type]
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        max_rounds=2,
    )
    state: dict[str, Any] = {
        "messages": [HumanMessage(content="hi bro")],
        "routing_decision": RoutingDecision(mode="direct", response_tier="fast"),
        "context": {},
    }
    out = await nodes.direct_respond(state, {})  # type: ignore[arg-type]
    assert out["final_response"] == "fast-reply"
    assert len(fast.calls) == 1
    assert fast.bound_tools == []
    assert primary.calls == []


@pytest.mark.asyncio
async def test_direct_respond_falls_back_to_primary_when_plan_or_preset_active() -> None:
    primary = _StubChatModel("primary-reply")
    fast = _StubChatModel("fast-reply")
    nodes = RootGraphNodes(
        llm=primary,  # type: ignore[arg-type]
        fast_llm=fast,  # type: ignore[arg-type]
        registry=AgentRegistry(),
        planner=None,  # type: ignore[arg-type]
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        max_rounds=2,
    )
    plan_state_turn: dict[str, Any] = {
        "messages": [HumanMessage(content="hi")],
        "routing_decision": RoutingDecision(mode="direct", response_tier="fast"),
        "plan_state": PlanState(active=True, entered=True),
        "context": {},
    }
    out_plan = await nodes.direct_respond(plan_state_turn, {})  # type: ignore[arg-type]
    assert out_plan["final_response"] == "primary-reply"
    assert fast.calls == []
    assert len(primary.calls) == 1
    assert len(primary.bound_tools) == 1

    preset_turn: dict[str, Any] = {
        "messages": [HumanMessage(content="hi")],
        "routing_decision": RoutingDecision(mode="direct", response_tier="fast"),
        "context": {"preset_id": "review"},
    }
    out_preset = await nodes.direct_respond(preset_turn, {})  # type: ignore[arg-type]
    assert out_preset["final_response"] == "primary-reply"
    assert fast.calls == []
    assert len(primary.calls) == 2
