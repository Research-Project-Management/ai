"""Unit tests for `RootGraphNodes.direct_respond` system instructions."""

from __future__ import annotations

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.orchestrator.context_policy import SlidingWindowContextPolicy
from ai.orchestrator.contracts import (
    AgentName,
    AgentRegistry,
    AgentSpec,
    RoutePlanner,
    RoutingDecision,
)
from ai.orchestrator.nodes import RootGraphNodes
from ai.orchestrator.policies.registry import DEFAULT_POLICIES, PolicyContext
from ai.orchestrator.prompts import DIRECT_RESPOND_SYSTEM_PROMPT
from ai.shared.contracts.agent_spec import RootState
from ai.shared.contracts.run_control import RunUsage


class _NoopPlanner(RoutePlanner):
    async def plan(
        self,
        state: RootState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RoutingDecision, RunUsage]:
        del state, registry, config
        return RoutingDecision(mode="direct", targets=(), needs_followup=False), RunUsage()


async def test_direct_respond_prepends_flux_identity_and_language_system_prompt() -> None:
    """Direct responses must include Flux identity and user-language instructions first."""
    captured: list[list[BaseMessage]] = []

    def _fake_chat(inp: LanguageModelInput) -> AIMessage:
        assert isinstance(inp, list)
        msgs = [m for m in inp if isinstance(m, BaseMessage)]
        assert len(msgs) == len(inp)
        captured.append(msgs)
        return AIMessage(content="Xin chào! Tôi là Flux AI Assistant.")

    nodes = RootGraphNodes(
        llm=RunnableLambda(_fake_chat),
        registry=AgentRegistry(),
        planner=_NoopPlanner(),
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        has_blocking_guards=False,
        max_rounds=2,
    )
    state: RootState = {
        "messages": [HumanMessage(content="xin chào")],
        "round_count": 0,
    }

    result = await nodes.direct_respond(state, {})

    assert result["route"] == "direct"
    assert result["final_response"] == "Xin chào! Tôi là Flux AI Assistant."
    assert len(captured) == 1
    sent = captured[0]
    assert isinstance(sent[0], SystemMessage)
    assert isinstance(sent[0].content, str)
    assert sent[0].content.startswith(DIRECT_RESPOND_SYSTEM_PROMPT)
    assert "Flux AI Assistant" in sent[0].content
    assert "same language" in sent[0].content
    assert isinstance(sent[1], HumanMessage)
    assert sent[1].content == "xin chào"


def test_active_editor_edit_policy_upgrades_direct_followup_to_editor_agent() -> None:
    """When active page context exists, edit/apply follow-ups must never fall back to `direct`."""

    async def _noop_editor(state: RootState, config: RunnableConfig) -> str:
        del state, config
        return "patched"

    registry = AgentRegistry(
        [AgentSpec(name=AgentName.EDITOR, description="LaTeX editor", handler=_noop_editor)]
    )
    direct_decision = RoutingDecision(mode="direct", reasoning="router fallback")

    upgraded = DEFAULT_POLICIES.apply(
        direct_decision,
        PolicyContext(
            query="sửa nội dung đi, ở đây tôi thấy trên đoạn chat tôi với bạn thôi",
            request_context={"page_id": "page-123", "active_file_path": "main.tex"},
            prior_outputs=(),
            registry=registry,
            has_delegation_token=True,
        ),
    )
    assert upgraded.mode == "delegate"
    assert len(upgraded.targets) == 1
    assert upgraded.targets[0].agent == AgentName.EDITOR

    greeting = DEFAULT_POLICIES.apply(
        direct_decision,
        PolicyContext(
            query="xin chào bạn",
            request_context={"page_id": "page-123", "active_file_path": "main.tex"},
            prior_outputs=(),
            registry=registry,
            has_delegation_token=True,
        ),
    )
    assert greeting.mode == "direct"
