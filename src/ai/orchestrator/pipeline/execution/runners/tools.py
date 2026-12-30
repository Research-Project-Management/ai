"""Live L3/L4 tool assembly and replay-safe direct tool execution."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp

from ai.shared.contracts.interaction import (
    TodoItem,
    coerce_todo_items,
    validate_todo_list,
)
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.space_identity import resolve_agent_space_scope
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.skills import SkillRegistry, create_load_skill_tool
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.interaction import (
    create_ask_user_tool,
    create_todo_write_tool,
)
from ai.shared.workflow.tools import create_remember_preference_tool

logger = logging.getLogger(__name__)

MAX_tool_roundS = 3
# Keep interrupt and write tools ordered; read-only tools may still fan out concurrently.
_SEQUENTIAL_TOOL_NAMES = frozenset(
    {"ask_user_question", "todo_write", "remember_preference"}
)


@dataclass(frozen=True)
class DirectToolExecutionResult:
    """Outputs produced by executing one batch of direct tool calls."""

    tool_messages: list[ToolMessage]
    todos: list[TodoItem] | None = None


@dataclass(frozen=True)
class DirectToolStateDelta:
    """Typed state update produced by a stateful direct tool reducer."""

    todos: list[TodoItem] | None = None


class DirectToolStateReducer(Protocol):
    """Protocol mapping a direct tool invocation result to optional workflow-state updates."""

    def __call__(
        self,
        raw_args: Any,
        result_text: str,
    ) -> DirectToolStateDelta: ...


def _reduce_todo_write(
    raw_args: Any,
    result_text: str,
) -> DirectToolStateDelta:
    del result_text
    if not (isinstance(raw_args, dict) and isinstance(raw_args.get("todos"), list)):
        return DirectToolStateDelta()
    try:
        coerced = coerce_todo_items(raw_args["todos"])
        parsed = [TodoItem.model_validate(item) for item in coerced]
        validated, _ = validate_todo_list(parsed, allow_parallel_in_progress=False)
        return DirectToolStateDelta(todos=list(validated))
    except (ValueError, TypeError):
        # Invalid todo payloads are already reported back to the model by the tool.
        return DirectToolStateDelta()


DEFAULT_DIRECT_TOOL_REDUCERS: Mapping[str, DirectToolStateReducer] = {
    "todo_write": _reduce_todo_write,
}


def resolve_space_id(state: WorkflowState, config: RunnableConfig) -> str:
    """Resolve active space ID from RunnableConfig or workflow context."""
    configurable = config.get("configurable") or {}
    context = state.get("context") or {}
    if not any(
        str(source.get(field) or "").strip()
        for source in (configurable, context)
        for field in ("space_id", "space_type")
    ):
        return ""
    identity = resolve_agent_space_scope(configurable, context)
    return identity.space_id


def build_toolset(
    *,
    state: WorkflowState,
    config: RunnableConfig,
    space_memory: SpaceMemory | None = None,
    skill_registry: SkillRegistry,
) -> list[BaseTool]:
    """Assemble the live toolset for the execution tool runner."""
    tools: list[BaseTool] = [
        create_todo_write_tool(),
        create_ask_user_tool(is_subagent=False),
        create_load_skill_tool(skill_registry),
    ]

    space_id = resolve_space_id(state, config)
    if space_memory is not None and space_id:
        tools.append(create_remember_preference_tool(space_memory, space_id))

    return tools


def _bind_if_supported(llm: ChatRunnable, tools: Sequence[BaseTool]) -> Any:
    if not tools:
        return llm
    binder = getattr(llm, "bind_tools", None)
    if not callable(binder):
        return llm
    try:
        return binder(list(tools))
    except NotImplementedError:
        # Fake/static runnables in unit tests may not implement tool binding.
        return llm


async def invoke_model(
    *,
    llm: ChatRunnable,
    tools: Sequence[BaseTool],
    prompt_messages: Sequence[BaseMessage],
    config: RunnableConfig,
) -> tuple[AIMessage, RunUsage]:
    """Invoke the LLM once with optional live tools bound (replay-safe seam)."""
    bound = _bind_if_supported(llm, tools)
    response: AIMessage = await bound.ainvoke(list(prompt_messages), config=config)
    return response, RunUsage.from_message(response)


async def _invoke_single_direct_tool(
    call: Mapping[str, Any],
    tool_map: Mapping[str, BaseTool],
    config: RunnableConfig,
) -> tuple[str, Any, ToolMessage]:
    name = str(call.get("name") or "")
    call_id = str(call.get("id") or name)
    raw_args = call.get("args") or {}
    tool = tool_map.get(name)
    if tool is None:
        return name, raw_args, ToolMessage(content=f"Unknown tool: {name}", tool_call_id=call_id)
    try:
        result = await tool.ainvoke(raw_args, config=config)
    except GraphBubbleUp:
        raise
    except (ValueError, TypeError, RuntimeError, KeyError, OSError, httpx.HTTPError) as exc:
        # Surface recoverable tool errors back to the model as a ToolMessage.
        logger.warning("Direct tool '%s' failed: %s", name, exc)
        result = f"Tool error ({name}): {exc}"

    text = result if isinstance(result, str) else json.dumps(result, default=str)
    return name, raw_args, ToolMessage(content=text, tool_call_id=call_id)


async def execute_tool_calls(
    *,
    tool_calls: Sequence[Mapping[str, Any]],
    tools: Sequence[BaseTool],
    config: RunnableConfig,
    state_reducers: Mapping[str, DirectToolStateReducer] = DEFAULT_DIRECT_TOOL_REDUCERS,
) -> DirectToolExecutionResult:
    """Execute one batch of direct tool calls in a dedicated graph node so `interrupt()` never replays LLM."""
    tool_map = {tool.name: tool for tool in tools}
    executed: list[tuple[str, Any, ToolMessage]] = []

    idx = 0
    total = len(tool_calls)
    while idx < total:
        call = tool_calls[idx]
        name = str(call.get("name") or "")
        if name in _SEQUENTIAL_TOOL_NAMES:
            executed.append(await _invoke_single_direct_tool(call, tool_map, config))
            idx += 1
            continue

        batch: list[Mapping[str, Any]] = []
        while (
            idx < total and str(tool_calls[idx].get("name") or "") not in _SEQUENTIAL_TOOL_NAMES
        ):
            batch.append(tool_calls[idx])
            idx += 1

        if len(batch) == 1:
            executed.append(await _invoke_single_direct_tool(batch[0], tool_map, config))
        else:
            batch_results = await asyncio.gather(
                *(_invoke_single_direct_tool(c, tool_map, config) for c in batch)
            )
            executed.extend(batch_results)

    tool_messages: list[ToolMessage] = []
    updated_todos: list[TodoItem] | None = None

    for name, raw_args, msg in executed:
        tool_messages.append(msg)
        reducer = state_reducers.get(name)
        if reducer is not None:
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            delta = reducer(raw_args, text)
            if delta.todos is not None:
                updated_todos = delta.todos

    return DirectToolExecutionResult(
        tool_messages=tool_messages,
        todos=updated_todos,
    )


__all__ = [
    "DEFAULT_DIRECT_TOOL_REDUCERS",
    "MAX_tool_roundS",
    "DirectToolExecutionResult",
    "DirectToolStateDelta",
    "DirectToolStateReducer",
    "build_toolset",
    "execute_tool_calls",
    "invoke_model",
    "resolve_space_id",
]
