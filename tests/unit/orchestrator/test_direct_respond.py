"""Unit tests for `RootGraphNodes.direct_executor` system instructions."""

from __future__ import annotations

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.harness.governance.policy import DEFAULT_POLICIES, PolicyContext
from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.orchestrator.prompting.prompts import DIRECT_RESPOND_SYSTEM_PROMPT
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState


class _NoopPlanner(RoutePlanner):
    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        del state, registry, config
        return RouteDecision(mode="direct", targets=(), needs_followup=False), RunUsage()


async def test_direct_executor_prepends_flux_identity_and_language_system_prompt() -> None:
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
    state: WorkflowState = {
        "messages": [HumanMessage(content="xin chào")],
        "round_count": 0,
    }

    result = await nodes.direct_executor(state, {})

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

    async def _noop_editor(state: WorkflowState, config: RunnableConfig) -> str:
        del state, config
        return "patched"

    registry = AgentRegistry(
        [AgentDefinition(name=AgentName.EDITOR, description="LaTeX editor", handler=_noop_editor)]
    )
    direct_decision = RouteDecision(mode="direct", reasoning="router fallback")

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
