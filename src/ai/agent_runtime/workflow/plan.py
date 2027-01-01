"""Shared planner contract: `ToolAgentConfig`, `PlannedCall`, `ActionPlan`, and one reasoning step."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import (
    extract_text,
    is_unexpected_tool_call_error,
    parse_json_object,
    strip_reasoning,
    with_nostream,
)
from ai.shared.prompting.composer import build_prompt_message
from ai.shared.prompting.primitives import PLAIN_JSON_SENTINEL

ToolHitlPolicy = Literal["destructive", "all_writes", "readonly"]


class ToolAgentConfig(BaseModel):
    """Immutable bounded execution and HITL safety configuration for tool-using agents."""

    model_config = ConfigDict(frozen=True)

    max_steps: int = Field(default=6, ge=1, le=12)
    agent_timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)
    tool_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    hitl_policy: ToolHitlPolicy = "destructive"


class PlannedCall(BaseModel):
    """Single tool invocation emitted by the action planner."""

    model_config = ConfigDict(frozen=True)

    tool: str = Field(..., min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class ActionPlan(BaseModel):
    """Structured plan emitted on each reasoning step."""

    model_config = ConfigDict(frozen=True)

    action: Literal["call_tools", "clarify", "respond"]
    tool_calls: tuple[PlannedCall, ...] = ()
    clarify_questions: tuple[str, ...] = ()
    answer: str = ""
    reasoning: str = ""


def parse_action_plan(raw_text: str, *, max_calls: int) -> ActionPlan:
    """Parse planner JSON; any malformed output degrades to `respond` (synthesize)."""
    payload = parse_json_object(raw_text)
    if payload is None:
        return ActionPlan(action="respond", answer="", reasoning="fallback to synthesize")

    answer = str(payload.get("answer") or "").strip()
    reasoning = str(payload.get("reasoning") or "").strip()
    raw_action = payload.get("action")
    if raw_action == "clarify":
        raw_qs = payload.get("clarify_questions")
        questions: list[str] = []
        if isinstance(raw_qs, list):
            for q in raw_qs[:3]:
                clean_q = str(q or "").strip()
                if clean_q and clean_q not in questions:
                    questions.append(clean_q)
        elif isinstance(raw_qs, str) and raw_qs.strip():
            questions.append(raw_qs.strip())
        if not questions and answer:
            questions.append(answer)
        if questions:
            return ActionPlan(
                action="clarify",
                clarify_questions=tuple(questions),
                answer=answer,
                reasoning=reasoning,
            )
        return ActionPlan(action="respond", answer=answer, reasoning=reasoning)

    if raw_action != "call_tools":
        return ActionPlan(action="respond", answer=answer, reasoning=reasoning)

    calls: list[PlannedCall] = []
    raw_calls = payload.get("tool_calls")
    if isinstance(raw_calls, list):
        for item in raw_calls[:max_calls]:
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool") or "").strip()
            args = item.get("args")
            if tool:
                calls.append(
                    PlannedCall(
                        tool=tool,
                        args=dict(args) if isinstance(args, dict) else {},
                        reason=str(item.get("reason") or "").strip(),
                    )
                )

    if not calls:
        return ActionPlan(action="respond", answer=answer, reasoning=reasoning or "no tool calls")
    return ActionPlan(action="call_tools", tool_calls=tuple(calls), reasoning=reasoning)


def _extract_native_tool_calls(response: Any, *, max_calls: int) -> tuple[PlannedCall, ...]:
    """Extract LangChain native `AIMessage.tool_calls` into `PlannedCall` items."""
    raw_calls = getattr(response, "tool_calls", None)
    if not isinstance(raw_calls, list) or not raw_calls:
        return ()
    calls: list[PlannedCall] = []
    for item in raw_calls[:max_calls]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        args = item.get("args")
        if name:
            calls.append(
                PlannedCall(
                    tool=name,
                    args=dict(args) if isinstance(args, dict) else {},
                )
            )
    return tuple(calls)


def bind_planner_tools(
    llm: ChatRunnable,
    openai_tools: Sequence[dict[str, Any]] | None,
    *,
    enabled: bool = False,
) -> tuple[ChatRunnable, bool]:
    """Optionally bind OpenAI tool schemas onto `llm` when native tool-calling is enabled.

    Disabled by default (`enabled=False`) because Flux planner prompts enforce plain JSON output
    (`Do NOT invoke any native function or tool calls; return plain JSON text only`).
    """
    if not enabled:
        return llm, False
    bind_fn = getattr(llm, "bind_tools", None)
    if openai_tools and callable(bind_fn):
        try:
            return cast(ChatRunnable, bind_fn(openai_tools)), True
        except (NotImplementedError, TypeError):
            # Stub/test runnables without native tool binding fall back to JSON planning.
            return llm, False
    return llm, False


async def run_plan_step(
    llm: ChatRunnable,
    *,
    system_prompt: str,
    user_content: str,
    config: RunnableConfig,
    step: int,
    prior_usage: RunUsage | None,
    max_calls: int,
    tools: Sequence[dict[str, Any]] | None = None,
    native_tools_bound: bool = False,
) -> dict[str, Any]:
    """Run one planner LLM call using plain JSON contract (or native `tools` when opted-in)."""
    enforces_plain_json = PLAIN_JSON_SENTINEL.lower() in system_prompt.lower()
    runnable, bound_now = bind_planner_tools(
        llm,
        tools,
        enabled=bool(tools) and not enforces_plain_json,
    )
    used_native_tools = bound_now or native_tools_bound

    call_cfg = with_nostream(config)
    try:
        response = await runnable.ainvoke(
            [build_prompt_message(system_prompt), HumanMessage(content=user_content)],
            config=call_cfg,
        )
    except GraphBubbleUp:
        raise
    except Exception as exc:
        if used_native_tools or not is_unexpected_tool_call_error(exc):
            raise
        retry_sys = (
            f"{system_prompt}\n\nCRITICAL: Native tool calling is disabled. "
            "Respond ONLY with the raw JSON action object as plain text."
        )
        response = await runnable.ainvoke(
            [build_prompt_message(retry_sys), HumanMessage(content=user_content)],
            config=call_cfg,
        )
    usage = (prior_usage or RunUsage()).merge(RunUsage.from_message(response))

    native_calls = _extract_native_tool_calls(response, max_calls=max_calls)
    if native_calls:
        return {
            "step": step,
            "pending_calls": [c.model_dump() for c in native_calls],
            "approved_calls": [],
            "draft_answer": "",
            "done": False,
            "usage": usage,
        }

    raw_text = extract_text(response.content)
    plan = parse_action_plan(raw_text, max_calls=max_calls)
    if plan.action == "clarify" and plan.clarify_questions:
        summary = plan.answer or ("Clarification required: " + "; ".join(plan.clarify_questions))
        return {
            "step": step,
            "pending_calls": [],
            "approved_calls": [],
            "clarify_questions": list(plan.clarify_questions),
            "draft_answer": summary,
            "final_answer": summary,
            "done": True,
            "usage": usage,
        }
    if plan.action == "call_tools" and plan.tool_calls:
        return {
            "step": step,
            "pending_calls": [c.model_dump() for c in plan.tool_calls],
            "approved_calls": [],
            "draft_answer": "",
            "done": False,
            "usage": usage,
        }

    draft_answer = plan.answer
    if not draft_answer and used_native_tools:
        # When native tool-calling finishes without invoking a tool, the model's
        # plain-text reply IS the final answer (cuts simple read turns from 3 -> 2 LLM calls).
        cleaned = strip_reasoning(raw_text).strip()
        if cleaned and parse_json_object(cleaned) is None:
            draft_answer = cleaned

    return {
        "step": step,
        "pending_calls": [],
        "approved_calls": [],
        "draft_answer": draft_answer,
        "done": True,
        "usage": usage,
    }
