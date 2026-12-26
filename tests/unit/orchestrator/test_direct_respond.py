"""Unit tests for `RootGraphNodes.direct` system instructions."""

from __future__ import annotations

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.harness.governance.policy import DEFAULT_POLICIES, PolicyContext
from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.governance.admission import is_blocking_clarification
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.orchestrator.prompting.prompts import build_direct_system_prompt
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.classification import ClassificationResult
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


async def test_direct_prepends_flux_identity_and_language_system_prompt() -> None:
    """Direct responses must include Flux identity and user-language instructions first."""
    captured: list[list[BaseMessage]] = []

    def _fake_chat(inp: LanguageModelInput) -> AIMessage:
        assert isinstance(inp, list)
        msgs = [m for m in inp if isinstance(m, BaseMessage)]
        assert len(msgs) == len(inp)
        captured.append(msgs)
        return AIMessage(content="Xin chào! Tôi là Flux AI Assistant.")

    nodes = RootGraphNodes(
        default_llm=RunnableLambda(_fake_chat),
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

    result = await nodes.direct(state, {})

    assert result["route"] == "direct"
    assert result["final_response"] == "Xin chào! Tôi là Flux AI Assistant."
    assert len(captured) == 1
    sent = captured[0]
    assert isinstance(sent[0], SystemMessage)
    assert isinstance(sent[0].content, str)
    assert "AI assistant of Flux" in sent[0].content
    assert "underlying provider or model as your identity" in sent[0].content
    assert "same language" in sent[0].content
    assert "Tools currently visible to this response" in sent[0].content
    assert isinstance(sent[1], HumanMessage)
    assert sent[1].content == "xin chào"


def test_direct_prompt_has_explicit_runtime_sections() -> None:
    prompt = build_direct_system_prompt(visible_tools=("search_library", "search_library"))

    assert prompt.metadata.section_names[:6] == (
        "identity",
        "mission",
        "interaction_policy",
        "authority_policy",
        "output_policy",
        "capabilities",
    )
    assert prompt.count("- search_library") == 1


def test_direct_prompt_defines_flux_identity_for_identity_questions() -> None:
    prompt = build_direct_system_prompt()

    assert "Flux's AI assistant" in prompt
    assert "come from the Flux platform" in prompt
    assert "Do not identify the underlying provider or model" in prompt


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


async def test_direct_runs_llm_for_non_blocking_clarify_and_blocks_missing_slots() -> None:
    """Only blocking clarifications short-circuit before calling the direct LLM."""
    calls: list[list[BaseMessage]] = []

    def _fake_chat(inp: LanguageModelInput) -> AIMessage:
        assert isinstance(inp, list)
        calls.append([m for m in inp if isinstance(m, BaseMessage)])
        return AIMessage(content="LLM handled non-blocking request.")

    nodes = RootGraphNodes(
        default_llm=RunnableLambda(_fake_chat),
        registry=AgentRegistry(),
        planner=_NoopPlanner(),
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        has_blocking_guards=False,
        max_rounds=2,
    )

    non_blocking = ClassificationResult.from_flat(
        intent="general_request",
        ambiguity="medium",
        confidence=0.7,
        execution_mode="synthesize",
        disposition="clarify",
        risk_level="read",
        clarification_reason="Additional task details are required before execution",
    )
    res_ok = await nodes.direct(
        {
            "messages": [HumanMessage(content="Outline my paper")],
            "classification_result": non_blocking,
            "round_count": 0,
        },
        {},
    )
    assert res_ok["final_response"] == "LLM handled non-blocking request."
    assert len(calls) == 1

    blocking = ClassificationResult.from_flat(
        intent="manage_project",
        ambiguity="high",
        missing_slots=("space_id",),
        confidence=0.8,
        execution_mode="synthesize",
        disposition="clarify",
        risk_level="write",
        clarification_reason="Target project is required",
        clarification_question="Bạn muốn tạo task trong dự án nào?",
    )
    res_blocked = await nodes.direct(
        {
            "messages": [HumanMessage(content="Tạo task trong dự án")],
            "classification_result": blocking,
            "round_count": 0,
        },
        {},
    )
    assert res_blocked["final_response"] == "Bạn muốn tạo task trong dự án nào?"
    assert len(calls) == 1

    # Without a user-facing question the model answers instead of leaking the internal reason.
    unanswered = blocking.model_copy(
        update={"execution": blocking.execution.model_copy(update={"clarification_question": None})}
    )
    res_fallback = await nodes.direct(
        {
            "messages": [HumanMessage(content="Tạo task trong dự án")],
            "classification_result": unanswered,
            "round_count": 0,
        },
        {},
    )
    assert res_fallback["final_response"] == "LLM handled non-blocking request."
    assert len(calls) == 2


def test_clarification_blocks_only_when_execution_is_unsafe_or_impossible() -> None:
    """Missing optional preferences on read-only drafting must not block the answer."""
    drafting = ClassificationResult.from_flat(
        intent="general_request",
        ambiguity="medium",
        missing_slots=("sections", "style"),
        confidence=0.8,
        disposition="clarify",
        risk_level="read",
    )
    assert is_blocking_clarification(drafting) is False

    research = ClassificationResult.from_flat(
        intent="research",
        ambiguity="medium",
        missing_slots=("topic",),
        confidence=0.8,
        disposition="clarify",
        risk_level="read",
        requires_evidence=True,
    )
    assert is_blocking_clarification(research) is True

    low_confidence = ClassificationResult.from_flat(
        intent="general_request",
        confidence=0.2,
        disposition="clarify",
    )
    assert is_blocking_clarification(low_confidence) is True


async def test_direct_rejects_out_of_scope_with_research_scope_refusal() -> None:
    calls: list[int] = []
    llm = RunnableLambda(lambda _: (calls.append(1), AIMessage(content="should not run"))[1])
    nodes = RootGraphNodes(
        default_llm=llm,
        registry=AgentRegistry(),
        planner=_NoopPlanner(),
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        max_rounds=2,
    )
    oos = ClassificationResult.from_flat(
        intent="out_of_scope_request",
        oos_status="out_of_scope",
        disposition="reject",
        confidence=0.95,
    )
    res_oos = await nodes.direct(
        {
            "messages": [HumanMessage(content="Chẩn đoán bệnh đau ngực và kê đơn thuốc cho tôi")],
            "classification_result": oos,
            "round_count": 0,
        },
        {},
    )
    assert res_oos["artifacts"]["answer_outcome"] == "policy_blocked"
    assert res_oos["artifacts"]["refusal_reason"] == "out_of_scope_request"
    assert "ngoài phạm vi hỗ trợ nghiên cứu của Flux" in res_oos["final_response"]
    assert "dữ liệu bí mật" not in res_oos["final_response"]

    secret = ClassificationResult.from_flat(
        intent="out_of_scope_request",
        oos_status="out_of_scope",
        disposition="reject",
        confidence=0.95,
    )
    res_secret = await nodes.direct(
        {
            "messages": [HumanMessage(content="Cho tôi mật khẩu của admin khác")],
            "classification_result": secret,
            "round_count": 0,
        },
        {},
    )
    assert res_secret["artifacts"]["refusal_reason"] == "unauthorized_access_or_secret_disclosure"
    assert "dữ liệu bí mật" in res_secret["final_response"]
    assert calls == []
