"""Regression tests for live Multi-Agent L4 and LLM Gateway resilience defects."""

from __future__ import annotations

import json

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from ai.orchestrator.governance.context_policy import render_context_policy
from ai.orchestrator.pipeline.planner.supervisor import LLMSupervisorPlanner
from ai.orchestrator.pipeline.worker.normalization import normalize_agent_output
from ai.orchestrator.prompting.context_sections import render_request_context
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.interaction import ClarificationQuestion
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import build_chat_model
from ai.shared.llm.output import parse_json_object
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.workflow.interaction import create_ask_user_tool
from ai.shared.workflow.plan import run_plan_step


class _RateLimit429Error(RuntimeError):
    status_code = 429


def test_reasoning_agent_role_caps_otpm_tokens_and_reasoning_effort() -> None:
    """Reasoning `agent` models (`qwen3`, `gpt-oss`) default to `reasoning_effort='low'` and `<1000` OTPM cap."""
    cfg = LLMConfig(
        base_url="https://primary.example/v1",
        api_key=SecretStr("sk-primary"),
        model="gemini-2.5-flash",
        agent_model="qwen/qwen3.8-27b",
        agent_base_url="https://api.groq.com/openai/v1",
        agent_api_key=SecretStr("sk-groq"),
        orchestrator_model="openai/gpt-oss-20b",
        orchestrator_base_url="https://api.groq.com/openai/v1",
        orchestrator_api_key=SecretStr("sk-groq"),
    )
    assert cfg.effective_reasoning_effort("specialist", "qwen/qwen3.8-27b") == "none"
    assert cfg.effective_reasoning_effort("control", "openai/gpt-oss-20b") == "low"
    assert cfg.effective_reasoning_effort("response", "gemini-2.5-flash") is None

    agent_client = build_chat_model(cfg, role="agent")
    assert getattr(agent_client, "max_tokens", None) == 800
    assert getattr(agent_client, "reasoning_effort", None) == "none"

    default_client = build_chat_model(cfg, role="default")
    assert getattr(default_client, "max_tokens", None) is None
    assert getattr(default_client, "reasoning_effort", None) is None


@pytest.mark.asyncio
async def test_cross_role_provider_failover_and_cooldown_on_429() -> None:
    """When a distinct role endpoint hits 429, `ContextAwareChatRunnable` fails over to primary `default` and cools down."""
    cfg = LLMConfig(
        base_url="https://primary.example/v1",
        api_key=SecretStr("sk-primary"),
        model="gemini-2.5-flash",
        orchestrator_model="openai/gpt-oss-20b",
        orchestrator_base_url="https://api.groq.com/openai/v1",
        orchestrator_api_key=SecretStr("sk-groq"),
    )
    hits: list[str] = []

    def _groq_429(_inp: LanguageModelInput) -> AIMessage:
        hits.append("groq_primary")
        raise _RateLimit429Error("429 Rate limit reached on tokens per day (TPD)")

    def _default_fallback(_inp: LanguageModelInput) -> AIMessage:
        hits.append("default_platform")
        return AIMessage(content='{"mode": "direct"}')

    proxy = ContextAwareChatRunnable(
        RunnableLambda(_groq_429),
        config=cfg,
        role="orchestrator",
    )
    proxy._cross_role_fallback = RunnableLambda(_default_fallback)

    # First call hits 429 on Groq and transparently recovers via primary default provider
    r1 = await proxy.ainvoke("route-1")
    assert r1.content == '{"mode": "direct"}'
    # Second call during 60s cooldown routes directly to default provider without hammering Groq
    r2 = await proxy.ainvoke("route-2")
    assert r2.content == '{"mode": "direct"}'
    assert hits == ["groq_primary", "default_platform", "default_platform"]


@pytest.mark.asyncio
async def test_supervisor_and_tool_planner_recover_from_tool_choice_none_400() -> None:
    """Both `LLMSupervisorPlanner` and `run_plan_step` retry cleanly on `Tool choice is none, but model called a tool`."""
    calls = {"router": 0, "agent": 0}

    def _flaky_router(_inp: LanguageModelInput) -> AIMessage:
        calls["router"] += 1
        if calls["router"] == 1:
            raise ValueError("Error code: 400 - Tool choice is none, but model called a tool")
        return AIMessage(
            content='Routing object:\n{"mode": "delegate", "targets": [{"agent": "rag_agent", "instruction": "Read doc"}]}'
        )

    registry = AgentRegistry(
        [AgentDefinition(name="rag_agent", description="RAG", handler=lambda s, c: s)]
    )
    planner = LLMSupervisorPlanner(RunnableLambda(_flaky_router))
    state: WorkflowState = {"messages": [HumanMessage(content="Summarize attached report")]}
    decision, _ = await planner.plan(state, registry, config={})
    assert calls["router"] == 2
    assert decision.mode == "delegate"
    assert decision.targets[0].agent == "rag_agent"

    def _flaky_agent(_inp: LanguageModelInput) -> AIMessage:
        calls["agent"] += 1
        if calls["agent"] == 1:
            raise ValueError("Error code: 400 - Tool choice is none, but model called a tool")
        return AIMessage(
            content=json.dumps(
                {"action": "clarify", "clarify_questions": ["Which file should be moved?"]}
            )
        )

    step_out = await run_plan_step(
        RunnableLambda(_flaky_agent),
        system_prompt="Return plain JSON text only.",
        user_content="Move one of the files",
        config={},
        step=1,
        prior_usage=None,
        max_calls=3,
    )
    assert calls["agent"] == 2
    assert step_out["clarify_questions"] == ["Which file should be moved?"]


@pytest.mark.asyncio
async def test_json_prose_extraction_think_stripping_and_ask_user_coercion() -> None:
    """Unfenced JSON parses, `<think>` strips from `AgentResult`, and `ask_user_question` coerces extra LLM keys."""
    parsed = parse_json_object(
        '<think>Analyzing...</think>\nDecision: {"mode": "synthesize", "reasoning": "done"} Trailing note.'
    )
    assert parsed == {"mode": "synthesize", "reasoning": "done"}

    norm = normalize_agent_output(
        "rag_agent",
        AgentResult(agent="rag_agent", content="<think>Internal CoT</think>Verified answer."),
    )
    assert norm.content == "Verified answer."

    coerced_q = ClarificationQuestion.model_validate(
        {
            "question": "Which target folder?",
            "options": ["documents", {"label": "archive", "extra_key": True}],
            "N/A": False,
        }
    )
    assert coerced_q.id == "q1"
    assert [o.label for o in coerced_q.options] == ["documents", "archive"]

    ask_tool = create_ask_user_tool(is_subagent=False)
    stateless_out = await ask_tool.ainvoke(
        {
            "questions": [
                {
                    "question": "How many trailing lines should be displayed?",
                    "options": ["(Recommended) 20 lines", "50 lines"],
                    "N/A": False,
                }
            ]
        }
    )
    assert "How many trailing lines should be displayed?" in stateless_out

    dual_ctx = render_request_context({"document_ids": ["doc-1"], "search_mode": "web"})
    assert "use `rag_agent` and `web_search_agent` in parallel" in render_context_policy(
        {"document_ids": ["doc-1"], "search_mode": "web"}
    )
    assert "use `rag_agent` and `web_search_agent` in parallel" not in dual_ctx
