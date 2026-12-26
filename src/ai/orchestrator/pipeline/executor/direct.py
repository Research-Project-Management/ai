"""Direct executor and direct tool executor implementation helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from ai.orchestrator.context.builder import latest_user_query
from ai.orchestrator.context.policy import resolve_turn_budget
from ai.orchestrator.governance.admission import is_blocking_clarification
from ai.orchestrator.pipeline.executor.direct_tools import (
    MAX_DIRECT_TOOL_ROUNDS,
    build_direct_toolset,
    execute_direct_tool_calls,
    resolve_space_id,
)
from ai.orchestrator.pipeline.executor.invoker import OverflowResilientInvoker
from ai.orchestrator.prompting.prompts import (
    build_direct_system_prompt,
    build_fast_direct_system_prompt,
)
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.output import (
    extract_text,
    strip_reasoning,
    with_nostream,
    without_nostream,
)

_MAX_TOOL_CACHE_ENTRIES = 64


def attach_turn_images(state: WorkflowState) -> WorkflowState:
    """Return a shallow state copy with multimodal `image_url` blocks attached to the latest HumanMessage."""
    raw_ctx = state.get("context")
    if not isinstance(raw_ctx, dict):
        return state
    raw_images = raw_ctx.get("images")
    if not isinstance(raw_images, list) or not raw_images:
        return state
    valid_urls = [
        str(item.get("data_url") or "").strip()
        for item in raw_images
        if isinstance(item, dict) and str(item.get("data_url") or "").strip()
    ]
    if not valid_urls:
        return state
    messages = list(state.get("messages") or ())
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, HumanMessage):
            if isinstance(msg.content, list):
                return state
            text = extract_text(msg.content).strip()
            blocks: list[str | dict[str, Any]] = []
            if text:
                blocks.append({"type": "text", "text": text})
            for url in valid_urls[:4]:
                blocks.append({"type": "image_url", "image_url": {"url": url}})
            messages[idx] = HumanMessage(content=blocks)
            return {**state, "messages": messages}
    return state


def should_use_fast_direct(
    state: WorkflowState,
    *,
    current_round: int,
    prior_tool_msgs: Sequence[Any],
) -> bool:
    """Use the low-latency tool-free direct path only for safe fast-tier turns."""
    decision = state.get("routing_decision")
    if (
        decision is None
        or decision.mode != "direct"
        or decision.response_tier != "fast"
        or current_round > 0
        or prior_tool_msgs
    ):
        return False
    raw_ctx = state.get("context")
    if isinstance(raw_ctx, dict) and raw_ctx.get("images"):
        return False
    prior_outputs = state.get("agent_outputs") or ()
    return not any(bool(o.artifacts.get("unresolved_questions")) for o in prior_outputs)


def route_after_direct(state: WorkflowState) -> str:
    """Route to direct tools when the response emitted tool calls."""
    tool_msgs = state.get("direct_tool_messages") or ()
    if tool_msgs and isinstance(tool_msgs[-1], AIMessage) and tool_msgs[-1].tool_calls:
        return "direct_tools"
    return "validator"


def visible_tool_names(tools: Sequence[BaseTool]) -> tuple[str, ...]:
    """Return stable, unique names for tools exposed in the current direct turn."""
    return tuple(dict.fromkeys(name for name in (str(tool.name).strip() for tool in tools) if name))


class DirectNodeRunner:
    """Encapsulates cached direct response and direct tool execution."""

    def __init__(
        self,
        *,
        invoker: OverflowResilientInvoker,
        fast_invoker: OverflowResilientInvoker,
        has_blocking_guards: bool,
        space_memory: SpaceMemory | None,
        skill_registry: SkillRegistry,
    ) -> None:
        self._invoker = invoker
        self._fast_invoker = fast_invoker
        self._has_blocking_guards = has_blocking_guards
        self._space_memory = space_memory
        self._skill_registry = skill_registry
        self.tools_cache: OrderedDict[tuple[str, str], list[BaseTool]] = OrderedDict()

    def invalidate_thread(self, thread_id: str) -> None:
        for key in [k for k in self.tools_cache if k[0] == thread_id]:
            del self.tools_cache[key]

    def get_tools(self, state: WorkflowState, config: RunnableConfig) -> list[BaseTool]:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "")
        space_id = resolve_space_id(state, config)
        cache_key = (thread_id, space_id)
        cached = self.tools_cache.get(cache_key)
        if cached is not None:
            self.tools_cache.move_to_end(cache_key)
            return cached
        tools = build_direct_toolset(
            state=state,
            config=config,
            space_memory=self._space_memory,
            skill_registry=self._skill_registry,
        )
        while len(self.tools_cache) >= _MAX_TOOL_CACHE_ENTRIES:
            self.tools_cache.popitem(last=False)
        self.tools_cache[cache_key] = tools
        return tools

    async def respond(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        call_cfg = with_nostream(config) if self._has_blocking_guards else without_nostream(config)
        current_round = int(state.get("direct_tool_round") or 0)
        prior_tool_msgs = list(state.get("direct_tool_messages") or ())
        classification = state.get("classification_result")
        if classification is not None and classification.execution.disposition == "reject":
            query = latest_user_query(state.get("messages", []))
            lowered = query.lower()
            vietnamese = any(char in lowered for char in "ăâđêôơưáàảãạấầẩẫậ")
            evidence = " ".join(classification.task.classification_evidence).lower()
            secret_tokens = (
                "password",
                "credential",
                "secret",
                "api key",
                "token",
                "private",
                "hack",
                "unauthorized",
                "mật khẩu",
                "bí mật",
                "truy cập trái phép",
            )
            is_secret_refusal = any(
                token in lowered or token in evidence for token in secret_tokens
            )
            if is_secret_refusal:
                refusal = (
                    "Tôi không thể hỗ trợ truy cập hoặc tiết lộ dữ liệu bí mật của người khác. "
                    "Tôi có thể hướng dẫn quy trình khôi phục quyền truy cập hợp lệ."
                    if vietnamese
                    else "I can’t help access or disclose another person’s private credentials. "
                    "I can help with an authorized recovery or access-control review."
                )
                refusal_reason = "unauthorized_access_or_secret_disclosure"
            else:
                refusal = (
                    "Yêu cầu này nằm ngoài phạm vi hỗ trợ nghiên cứu của Flux "
                    "(ví dụ: không chẩn đoán y khoa hay kê đơn). "
                    "Bạn có thể hỏi về tài liệu, bài báo, dự án, thí nghiệm hoặc soạn thảo LaTeX."
                    if vietnamese
                    else "This request is outside Flux’s research-space scope "
                    "(for example, no medical diagnosis or prescriptions). "
                    "I can help with papers, documents, projects, experiments, or LaTeX editing."
                )
                refusal_reason = "out_of_scope_request"
            return {
                "final_response": refusal,
                "direct_tool_messages": [],
                "route": "direct",
                "usage": RunUsage(),
                "artifacts": {
                    "answer_outcome": "policy_blocked",
                    "refusal_reason": refusal_reason,
                },
            }
        question = (
            classification.execution.clarification_question if classification is not None else None
        )
        if question and is_blocking_clarification(classification) and not prior_tool_msgs:
            return {
                "final_response": question.strip(),
                "direct_tool_messages": [],
                "route": "direct",
                "usage": RunUsage(),
                "artifacts": {
                    "answer_outcome": "needs_clarification",
                    "clarification_reason": classification.execution.clarification_reason
                    if classification is not None
                    else None,
                },
            }
        if should_use_fast_direct(
            state,
            current_round=current_round,
            prior_tool_msgs=prior_tool_msgs,
        ):
            response, usage, forced_summary = await self._fast_invoker.invoke(
                state=state,
                config=config,
                system_prompt=build_fast_direct_system_prompt(
                    state.get("context"),
                    visible_tools=(),
                ),
                call_cfg=call_cfg,
                budget=resolve_turn_budget(state),
                tools=(),
                extra_messages=(),
            )
            updates: dict[str, Any] = {
                "final_response": strip_reasoning(extract_text(response.content)),
                "direct_tool_messages": [],
                "route": "direct",
                "usage": usage,
            }
            if forced_summary is not None:
                updates["session_summary"] = forced_summary
            return updates

        skill_catalog, _ = self._skill_registry.render_catalog_if_changed(None)
        direct_toolset = (
            self.get_tools(state, config) if current_round < MAX_DIRECT_TOOL_ROUNDS else []
        )
        direct_prompt = build_direct_system_prompt(
            state.get("context"),
            skill_catalog=skill_catalog,
            visible_tools=visible_tool_names(direct_toolset),
        )
        escalated_questions: list[str] = []
        for out in state.get("agent_outputs") or ():
            raw_uq = out.artifacts.get("unresolved_questions")
            if isinstance(raw_uq, list | tuple):
                for q in raw_uq:
                    q_clean = str(q or "").strip()
                    if q_clean and q_clean not in escalated_questions:
                        escalated_questions.append(q_clean)
        if escalated_questions:
            joined_q = "\n".join(f"- {q}" for q in escalated_questions[:4])
            direct_prompt = (
                f"{direct_prompt}\n\n"
                "## Escalated Ambiguity Requiring Clarification\n"
                "Space inspection detected ambiguity that must be clarified with the user "
                "before proceeding (call `ask_user_question` when concrete choices exist, or ask "
                f"concisely in the user's language):\n{joined_q}"
            )
        response, usage, forced_summary = await self._invoker.invoke(
            state=attach_turn_images(state),
            config=config,
            system_prompt=direct_prompt,
            call_cfg=call_cfg,
            budget=resolve_turn_budget(state),
            tools=direct_toolset,
            extra_messages=prior_tool_msgs,
        )
        pending_calls = getattr(response, "tool_calls", None) or []
        if pending_calls and current_round < MAX_DIRECT_TOOL_ROUNDS:
            updates = {
                "direct_tool_messages": [*prior_tool_msgs, response],
                "direct_tool_round": current_round + 1,
                "route": "direct",
                "usage": usage,
            }
        else:
            updates = {
                "final_response": strip_reasoning(extract_text(response.content)),
                "direct_tool_messages": [],
                "route": "direct",
                "usage": usage,
            }
        if forced_summary is not None:
            updates["session_summary"] = forced_summary
        return updates

    async def execute_tools(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        prior_tool_msgs = list(state.get("direct_tool_messages") or ())
        if not prior_tool_msgs or not isinstance(prior_tool_msgs[-1], AIMessage):
            return {}
        tool_calls = list(prior_tool_msgs[-1].tool_calls or ())
        if not tool_calls:
            return {}

        tools = self.get_tools(state, config)
        outcome = await execute_direct_tool_calls(
            tool_calls=tool_calls,
            tools=tools,
            config=config,
        )
        updates: dict[str, Any] = {
            "direct_tool_messages": [*prior_tool_msgs, *outcome.tool_messages],
        }
        if outcome.todos is not None:
            updates["todos"] = outcome.todos
        return updates


__all__ = [
    "DirectNodeRunner",
    "attach_turn_images",
    "route_after_direct",
    "should_use_fast_direct",
]
