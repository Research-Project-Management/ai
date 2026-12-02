"""Live L3/L4 tool assembly and replay-safe execution for `direct_respond` / `direct_tools`."""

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
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.errors import GraphBubbleUp
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from ai.shared.contracts.agent_spec import RootState
from ai.shared.contracts.interaction import (
    PlanState,
    TodoItem,
    coerce_todo_items,
    validate_todo_list,
)
from ai.shared.contracts.run_control import RunUsage
from ai.shared.extensions.mcp import (
    McpWorkspaceRegistry,
    StreamableHttpMcpTransport,
    build_mcp_langchain_tools,
)
from ai.shared.extensions.skills import SkillRegistry, create_load_skill_tool
from ai.shared.llm.factory import ChatRunnable
from ai.shared.persistence.memory import StoreSpaceMemory
from ai.shared.workflow.interaction import (
    create_ask_user_tool,
    create_exit_plan_mode_tool,
    create_todo_write_tool,
)

logger = logging.getLogger(__name__)

MAX_DIRECT_TOOL_ROUNDS = 3
_SEQUENTIAL_DIRECT_TOOLS = frozenset({"ask_user_question", "exit_plan_mode"})


class _RememberArgs(BaseModel):
    key: str = Field(..., min_length=2, max_length=64)
    value: str = Field(..., min_length=1, max_length=500)


@dataclass(frozen=True)
class DirectToolExecutionResult:
    """Outputs produced by executing one batch of direct tool calls."""

    tool_messages: list[ToolMessage]
    todos: list[TodoItem] | None = None
    plan_state: PlanState | None = None


@dataclass(frozen=True)
class DirectToolStateDelta:
    """Typed state update produced by a stateful direct tool reducer."""

    todos: list[TodoItem] | None = None
    plan_state: PlanState | None = None


class DirectToolStateReducer(Protocol):
    """Protocol mapping a direct tool invocation result to optional RootState updates."""

    def __call__(
        self,
        raw_args: Any,
        result_text: str,
        current_plan_state: PlanState | None,
    ) -> DirectToolStateDelta: ...


def _reduce_todo_write(
    raw_args: Any,
    result_text: str,
    current_plan_state: PlanState | None,
) -> DirectToolStateDelta:
    del result_text, current_plan_state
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


def _reduce_exit_plan_mode(
    raw_args: Any,
    result_text: str,
    current_plan_state: PlanState | None,
) -> DirectToolStateDelta:
    lowered = result_text.lower()
    if "approved" not in lowered or "rejected" in lowered:
        return DirectToolStateDelta()
    base_plan = current_plan_state or PlanState(active=True, entered=True)
    plan_md = str(raw_args.get("plan") or "") if isinstance(raw_args, dict) else ""
    return DirectToolStateDelta(
        plan_state=PlanState(
            active=False,
            entered=True,
            approved=True,
            draft=plan_md or base_plan.draft,
        )
    )


DEFAULT_DIRECT_TOOL_REDUCERS: Mapping[str, DirectToolStateReducer] = {
    "todo_write": _reduce_todo_write,
    "exit_plan_mode": _reduce_exit_plan_mode,
}


def _create_remember_tool(store: BaseStore, space_id: str) -> BaseTool:
    memory = StoreSpaceMemory(store)

    async def _remember(key: str, value: str) -> str:
        try:
            saved = await memory.put(space_id, key=key, value=value, source="agent")
        except ValueError as exc:
            # Return validation or quota errors to the model so it can adjust the key/value.
            return f"Could not save preference: {exc}"
        return f"Saved workspace preference `{saved.key}` = `{saved.value}`."

    return StructuredTool.from_function(
        coroutine=_remember,
        name="remember_preference",
        description=(
            "Save a durable workspace preference (e.g., citation_style, language, formatting rules) "
            "so future chats in this workspace remember it automatically."
        ),
        args_schema=_RememberArgs,
    )


def resolve_space_id(state: RootState, config: RunnableConfig) -> str:
    """Resolve active workspace/space ID from RunnableConfig or RootState context."""
    configurable = config.get("configurable") or {}
    ctx = state.get("context") or {}
    raw = configurable.get("space_id") or (ctx.get("space_id") if isinstance(ctx, dict) else "")
    return str(raw or "").strip()


_resolve_space_id = resolve_space_id


def build_direct_tools(
    *,
    state: RootState,
    config: RunnableConfig,
    store: BaseStore | None,
    skill_registry: SkillRegistry,
    mcp_registry: McpWorkspaceRegistry,
    http_client: httpx.AsyncClient | None = None,
) -> list[BaseTool]:
    """Assemble the live L3/L4 toolset for `direct_respond` (KV-cache friendly)."""
    tools: list[BaseTool] = [
        create_todo_write_tool(),
        create_ask_user_tool(is_subagent=False),
        create_load_skill_tool(skill_registry),
    ]
    plan_state = state.get("plan_state")
    if plan_state is not None and plan_state.entered:
        tools.append(create_exit_plan_mode_tool())

    space_id = _resolve_space_id(state, config)
    if store is not None and space_id:
        tools.append(_create_remember_tool(store, space_id))

    if space_id:
        for server in mcp_registry.list_servers(space_id):
            if not server.enabled:
                continue
            cfg = mcp_registry.get_config(space_id, server.slug)
            descriptors = mcp_registry.list_tools(space_id, server.slug)
            if cfg is None or not descriptors:
                continue
            transport = StreamableHttpMcpTransport(cfg, client=http_client)
            secret_vals = tuple(cfg.headers.values())
            tools.extend(
                build_mcp_langchain_tools(
                    descriptors,
                    transport,
                    tool_loading=cfg.tool_loading,
                    server_slug=cfg.slug,
                    secret_values=secret_vals,
                )
            )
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


async def invoke_direct_model(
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


async def execute_direct_tool_calls(
    *,
    tool_calls: Sequence[Mapping[str, Any]],
    tools: Sequence[BaseTool],
    config: RunnableConfig,
    current_plan_state: PlanState | None = None,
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
        if name in _SEQUENTIAL_DIRECT_TOOLS:
            executed.append(await _invoke_single_direct_tool(call, tool_map, config))
            idx += 1
            continue

        batch: list[Mapping[str, Any]] = []
        while idx < total and str(tool_calls[idx].get("name") or "") not in _SEQUENTIAL_DIRECT_TOOLS:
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
    updated_plan: PlanState | None = None

    for name, raw_args, msg in executed:
        tool_messages.append(msg)
        reducer = state_reducers.get(name)
        if reducer is not None:
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            delta = reducer(raw_args, text, updated_plan or current_plan_state)
            if delta.todos is not None:
                updated_todos = delta.todos
            if delta.plan_state is not None:
                updated_plan = delta.plan_state

    return DirectToolExecutionResult(
        tool_messages=tool_messages,
        todos=updated_todos,
        plan_state=updated_plan,
    )
