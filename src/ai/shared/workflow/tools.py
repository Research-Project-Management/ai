"""Shared cross-agent tools merged into specialist and direct registries."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, field_validator

from ai.shared.contracts.hooks import SpillStore
from ai.shared.contracts.interaction import TodoItem, coerce_todo_items, validate_todo_list
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.extensions.mcp import (
    McpServerConfig,
    McpToolDescriptor,
    McpTransport,
    McpWorkspaceRegistry,
    StreamableHttpMcpTransport,
    scrub_mcp_secrets,
)
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.workflow.events import TODO_UPDATED, LangGraphToolEvents


@dataclass(frozen=True)
class SharedToolResult:
    """Normalized result returned by a shared tool."""

    tool: str
    status: str = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[Any, ...] = ()


@dataclass(frozen=True)
class SharedToolSpec:
    """Agent-independent tool spec usable by any specialist with HITL confirmation support."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel, RunnableConfig], Awaitable[SharedToolResult]]
    risk_tier: str = "read"
    idempotent: bool = True
    confirmation_formatter: Callable[[dict[str, Any]], str] | None = None

    def format_confirmation(self, args: dict[str, Any]) -> str:
        if self.confirmation_formatter is not None:
            return self.confirmation_formatter(args)
        return f"Run `{self.name}` with {args}"

    def build_confirmation(
        self,
        *,
        interrupt_id: str,
        validated_args: dict[str, Any],
        known_titles: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        del known_titles
        return {
            "id": interrupt_id,
            "tool": self.name,
            "description": self.format_confirmation(validated_args),
            "args": validated_args,
            "allowed_decisions": ["approve", "reject"],
        }


class ReadSpillArgs(BaseModel):
    """Arguments for reading a character slice from a spilled tool output."""

    spill_id: str = Field(..., min_length=1, description="Spill ID from the spill notice.")
    offset: int = Field(default=0, ge=0, description="Zero-based character offset.")
    limit: int = Field(
        default=4000,
        ge=1,
        le=8000,
        description="Maximum number of characters to return (1..8000).",
    )


def read_spill_tool(store: SpillStore) -> SharedToolSpec:
    """Build the space-isolated `read_spill` tool backed by `store`."""

    async def _handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        args = ReadSpillArgs.model_validate(raw_args.model_dump())
        space_id = str((config.get("configurable") or {}).get("space_id") or "").strip()
        if not space_id:
            return SharedToolResult(
                tool="read_spill",
                status="error",
                error="Missing space_id in run configuration.",
            )
        chunk = await store.read_slice(
            space_id=space_id,
            spill_id=args.spill_id,
            offset=args.offset,
            limit=args.limit + 1,
        )
        if chunk is None:
            return SharedToolResult(
                tool="read_spill",
                status="error",
                error=f"Spill '{args.spill_id}' was not found or has expired.",
            )
        has_more = len(chunk) > args.limit
        content = chunk[: args.limit]
        return SharedToolResult(
            tool="read_spill",
            status="ok",
            data={
                "spill_id": args.spill_id,
                "offset": args.offset,
                "returned_chars": len(content),
                "has_more": has_more,
                "content": content,
            },
        )

    return SharedToolSpec(
        name="read_spill",
        description=(
            "Read a character window from a previously spilled tool output using its spill_id, "
            "offset, and limit."
        ),
        args_schema=ReadSpillArgs,
        handler=_handle,
    )


class RememberPreferenceArgs(BaseModel):
    """Arguments for saving a durable workspace preference across sessions."""

    key: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Short snake_case key (e.g. citation_style, language, latex_template).",
    )
    value: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Concise preference value to remember for future turns in this workspace.",
    )


_REMEMBER_DESCRIPTION = (
    "Save a durable workspace preference (such as citation style, language, or formatting "
    "rules) so future conversations in this space remember it automatically."
)


def create_remember_preference_tool(memory: SpaceMemory, space_id: str) -> BaseTool:
    """Create a LangChain `remember_preference` tool bound to `space_id` for direct mode."""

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
        description=_REMEMBER_DESCRIPTION,
        args_schema=RememberPreferenceArgs,
    )


def remember_preference_tool(memory: SpaceMemory) -> SharedToolSpec:
    """Build the space-isolated `remember_preference` tool backed by `SpaceMemory`."""

    async def _handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        args = RememberPreferenceArgs.model_validate(raw_args.model_dump())
        space_id = str((config.get("configurable") or {}).get("space_id") or "").strip()
        if not space_id:
            return SharedToolResult(
                tool="remember_preference",
                status="error",
                error="Missing space_id in run configuration.",
            )
        try:
            saved = await memory.put(space_id, key=args.key, value=args.value, source="agent")
        except ValueError as exc:
            # Return validation or cap errors as a tool observation so the planner can adjust.
            return SharedToolResult(
                tool="remember_preference",
                status="error",
                error=str(exc),
            )
        return SharedToolResult(
            tool="remember_preference",
            status="ok",
            data=saved.model_dump(),
        )

    return SharedToolSpec(
        name="remember_preference",
        description=_REMEMBER_DESCRIPTION,
        args_schema=RememberPreferenceArgs,
        handler=_handle,
        risk_tier="safe_write",
        idempotent=True,
    )


class TodoWriteArgs(BaseModel):
    """Arguments for replacing the live visible task checklist."""

    todos: list[TodoItem] = Field(
        default_factory=list,
        max_length=20,
        description="Full ordered checklist (at most 1 item may be in_progress).",
    )

    @field_validator("todos", mode="before")
    @classmethod
    def _coerce_todos(cls, value: Any) -> Any:
        return coerce_todo_items(value)


async def publish_validated_todos(
    todos: list[TodoItem],
    config: RunnableConfig,
    *,
    agent_name: str = "shared",
    allow_parallel_in_progress: bool = False,
) -> tuple[tuple[TodoItem, ...], str, list[dict[str, Any]]]:
    """Validate `todos`, emit `TODO_UPDATED`, and return `(validated, summary, serialized)`."""
    validated, summary = validate_todo_list(
        todos,
        allow_parallel_in_progress=allow_parallel_in_progress,
    )
    serialized = [item.model_dump() for item in validated]
    await LangGraphToolEvents(agent_name).dispatch(
        TODO_UPDATED,
        {"todos": serialized},
        config,
    )
    return validated, summary, serialized


def todo_write_tool() -> SharedToolSpec:
    """Build the `todo_write` shared tool for publishing visible multi-step task progress."""

    async def _handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        args = TodoWriteArgs.model_validate(raw_args.model_dump())
        try:
            validated, summary, serialized = await publish_validated_todos(
                args.todos,
                config,
                agent_name="shared",
                allow_parallel_in_progress=False,
            )
        except ValueError as exc:
            # Return validation failure to the planner so it can fix checklist invariants.
            return SharedToolResult(tool="todo_write", status="error", error=str(exc))

        in_progress = [item.content for item in validated if item.status == "in_progress"]
        done_count = sum(1 for item in validated if item.status == "completed")
        return SharedToolResult(
            tool="todo_write",
            status="ok",
            data={
                "summary": summary,
                "total": len(validated),
                "completed": done_count,
                "in_progress": in_progress[0] if in_progress else None,
                "todos": serialized,
            },
        )

    return SharedToolSpec(
        name="todo_write",
        description=(
            "Create or update the visible multi-step checklist for the current task. "
            "Always send the complete list; at most one item may be 'in_progress'."
        ),
        args_schema=TodoWriteArgs,
        handler=_handle,
        risk_tier="read",
        idempotent=True,
    )


class LoadSkillArgs(BaseModel):
    """Arguments for loading a specialized domain skill on demand."""

    name: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Exact skill name from <available_skills>.",
    )


def load_skill_tool(registry: SkillRegistry) -> SharedToolSpec:
    """Build the progressive-disclosure `load_skill` shared tool backed by `SkillRegistry`."""

    async def _handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        del config
        args = LoadSkillArgs.model_validate(raw_args.model_dump())
        skill = registry.get(args.name)
        if skill is None or not skill.model_invocable:
            known = ", ".join(s.name for s in registry.list_summaries())
            return SharedToolResult(
                tool="load_skill",
                status="error",
                error=f"Unknown skill '{args.name}'. Available skills: {known}",
            )
        return SharedToolResult(
            tool="load_skill",
            status="ok",
            data={
                "name": skill.name,
                "description": skill.description,
                "instructions": skill.instructions,
            },
        )

    return SharedToolSpec(
        name="load_skill",
        description=(
            "Load full step-by-step instructions for a specialized skill listed in "
            "<available_skills> when the task matches its domain."
        ),
        args_schema=LoadSkillArgs,
        handler=_handle,
        risk_tier="read",
        idempotent=True,
    )


class ListWorkspaceMcpToolsArgs(BaseModel):
    """Arguments for inspecting enabled workspace MCP servers and their discovered tools."""

    server_slug: str = Field(
        default="",
        max_length=32,
        description="Optional MCP server slug filter; leave empty to list all enabled servers.",
    )


class CallWorkspaceMcpToolArgs(BaseModel):
    """Arguments for invoking a registered workspace MCP tool under HITL policy governance."""

    tool_name: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Pinned MCP tool name (`mcp__<slug>__<tool>`) or raw tool name.",
    )
    server_slug: str = Field(
        default="",
        max_length=32,
        description="Optional MCP server slug when `tool_name` is a raw unprefixed name.",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON object arguments matching the MCP tool's input schema.",
    )


def _resolve_mcp_descriptor(
    mcp_registry: McpWorkspaceRegistry,
    space_id: str,
    *,
    tool_name: str,
    server_slug: str = "",
) -> tuple[McpServerConfig, McpToolDescriptor] | None:
    target_name = tool_name.strip()
    slug_filter = server_slug.strip().lower()
    for srv in mcp_registry.list_servers(space_id):
        if not srv.enabled:
            continue
        if slug_filter and srv.slug != slug_filter:
            continue
        cfg = mcp_registry.get_config(space_id, srv.slug)
        if cfg is None:
            continue
        for desc in mcp_registry.list_tools(space_id, srv.slug):
            if desc.pinned_name == target_name or desc.raw_name == target_name:
                return cfg, desc
    return None


def workspace_mcp_tools(
    mcp_registry: McpWorkspaceRegistry,
    *,
    http_client: httpx.AsyncClient | None = None,
    transport_factory: Callable[[McpServerConfig], McpTransport] | None = None,
) -> tuple[SharedToolSpec, SharedToolSpec]:
    """Build `(list_workspace_mcp_tools, call_workspace_mcp_tool)` for non-air-gapped specialists."""

    async def _list_handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        args = ListWorkspaceMcpToolsArgs.model_validate(raw_args.model_dump())
        space_id = str((config.get("configurable") or {}).get("space_id") or "").strip()
        if not space_id:
            return SharedToolResult(
                tool="list_workspace_mcp_tools",
                status="error",
                error="Missing space_id in run configuration.",
            )
        await mcp_registry.ahydrate_space(space_id)
        slug_filter = args.server_slug.strip().lower()
        entries: list[dict[str, Any]] = []
        for srv in mcp_registry.list_servers(space_id):
            if not srv.enabled or (slug_filter and srv.slug != slug_filter):
                continue
            for desc in mcp_registry.list_tools(space_id, srv.slug):
                entries.append(
                    {
                        "pinned_name": desc.pinned_name,
                        "server_slug": desc.server_slug,
                        "raw_name": desc.raw_name,
                        "description": desc.description,
                        "input_schema": desc.input_schema,
                    }
                )
        return SharedToolResult(
            tool="list_workspace_mcp_tools",
            status="ok",
            data={"space_id": space_id, "count": len(entries), "tools": entries},
        )

    async def _call_handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        args = CallWorkspaceMcpToolArgs.model_validate(raw_args.model_dump())
        space_id = str((config.get("configurable") or {}).get("space_id") or "").strip()
        if not space_id:
            return SharedToolResult(
                tool="call_workspace_mcp_tool",
                status="error",
                error="Missing space_id in run configuration.",
            )
        await mcp_registry.ahydrate_space(space_id)
        resolved = _resolve_mcp_descriptor(
            mcp_registry,
            space_id,
            tool_name=args.tool_name,
            server_slug=args.server_slug,
        )
        if resolved is None:
            return SharedToolResult(
                tool="call_workspace_mcp_tool",
                status="error",
                error=(
                    f"Workspace MCP tool '{args.tool_name}' not found or disabled in space "
                    f"'{space_id}'. Call `list_workspace_mcp_tools` first."
                ),
            )
        cfg, desc = resolved
        secret_vals = tuple(cfg.headers.values())
        transport = (
            transport_factory(cfg)
            if transport_factory is not None
            else StreamableHttpMcpTransport(cfg, client=http_client)
        )
        try:
            raw_res = await transport.call_tool(desc.raw_name, dict(args.arguments))
        except (httpx.HTTPError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
            # Return scrubbed MCP errors to the specialist planner instead of crashing the turn.
            return SharedToolResult(
                tool="call_workspace_mcp_tool",
                status="error",
                error=f"MCP tool error: {scrub_mcp_secrets(str(exc), secret_vals)}",
            )
        return SharedToolResult(
            tool="call_workspace_mcp_tool",
            status="ok",
            data={
                "tool": desc.pinned_name,
                "server_slug": desc.server_slug,
                "output": scrub_mcp_secrets(str(raw_res), secret_vals),
            },
        )

    def _format_mcp_confirm(validated: dict[str, Any]) -> str:
        t_name = str(validated.get("tool_name") or "mcp_tool")
        srv = str(validated.get("server_slug") or "").strip()
        target = f"{srv}/{t_name}" if srv else t_name
        return f"Invoke external workspace MCP tool `{target}`"

    list_spec = SharedToolSpec(
        name="list_workspace_mcp_tools",
        description=(
            "List enabled external MCP tools configured for the current workspace (`space_id`) "
            "along with their pinned names and argument schemas."
        ),
        args_schema=ListWorkspaceMcpToolsArgs,
        handler=_list_handle,
        risk_tier="read",
        idempotent=True,
    )
    call_spec = SharedToolSpec(
        name="call_workspace_mcp_tool",
        description=(
            "Invoke an enabled external MCP tool registered in the current workspace (`space_id`). "
            "Requires confirmation under write-gated HITL policies."
        ),
        args_schema=CallWorkspaceMcpToolArgs,
        handler=_call_handle,
        risk_tier="write",
        idempotent=False,
        confirmation_formatter=_format_mcp_confirm,
    )
    return list_spec, call_spec
