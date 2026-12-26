"""Unit tests for four-role LLM resolution and direct execution."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import SecretStr

from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.executor.direct_tools import execute_direct_tool_calls
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.orchestrator.pipeline.planner.parser import parse_routing_decision
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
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


@pytest.mark.asyncio
async def test_direct_tool_executor_keeps_todo_updates_sequential() -> None:
    active = 0
    max_active = 0
    execution_order: list[str] = []

    async def _write(value: str) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        execution_order.append(value)
        active -= 1
        return value

    tool = StructuredTool.from_function(
        coroutine=_write,
        name="todo_write",
        description="Write one complete current-turn checklist.",
    )
    calls = [
        {"id": "todo-1", "name": "todo_write", "args": {"value": "first"}},
        {"id": "todo-2", "name": "todo_write", "args": {"value": "second"}},
    ]

    await execute_direct_tool_calls(tool_calls=calls, tools=[tool], config={})

    assert max_active == 1
    assert execution_order == ["first", "second"]


def test_llm_config_fast_role_inherits_router_and_scopes_reasoning_effort() -> None:
    cfg = LLMConfig(
        base_url="https://primary.example/v1",
        api_keys=SecretStr("primary-key"),
        model="gemini-2.5-flash",
        reasoning_effort="low",
    )
    assert cfg.effective_default_model == "gemini-2.5-flash"
    assert cfg.effective_base_url("orchestrator") == "https://primary.example/v1"
    assert cfg.role_api_key_pool("orchestrator")[0].get_secret_value() == "primary-key"
    assert cfg.effective_reasoning_effort("orchestrator", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("orchestrator", "llama-3.3-70b-versatile") is None
    assert cfg.effective_reasoning_effort("default", "gemini-2.5-flash") is None

    explicit = LLMConfig(
        base_url="https://primary.example/v1",
        api_keys=SecretStr("primary-key"),
        model="gemini-2.5-flash",
    )
    assert explicit.effective_default_model == "gemini-2.5-flash"
    assert explicit.effective_base_url("orchestrator") == "https://primary.example/v1"
    assert explicit.role_api_key_pool("orchestrator")[0].get_secret_value() == "primary-key"


def test_parse_routing_decision_parses_fast_tier_only_for_direct() -> None:
    async def _agent_handler(state: WorkflowState, config: RunnableConfig) -> dict[str, object]:
        del state, config
        return {}

    registry = AgentRegistry(
        [AgentDefinition(name="rag_agent", description="RAG", handler=_agent_handler)]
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
async def test_direct_uses_default_llm_without_tools_for_fast_tier() -> None:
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
    out = await nodes.direct(state, {})
    assert out["final_response"] == "fast-reply"
    assert len(fast.calls) == 1
    assert fast.bound_tools == []
    assert primary.calls == []


@pytest.mark.asyncio
async def test_direct_falls_back_to_primary_when_images_present() -> None:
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
    image_turn = cast(
        WorkflowState,
        {
            "messages": [HumanMessage(content="Describe this figure")],
            "routing_decision": RouteDecision(mode="direct", response_tier="fast"),
            "context": {"images": [{"data_url": "data:image/png;base64,AAAA"}]},
        },
    )
    out = await nodes.direct(image_turn, {})
    assert out["final_response"] == "primary-reply"
    assert fast.calls == []
    assert len(primary.calls) == 1
    assert len(primary.bound_tools) == 1
