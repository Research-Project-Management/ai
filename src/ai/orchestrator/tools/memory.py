"""Tools for persisting durable preferences in a space."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ai.shared.contracts.identity.space import read_space_identity
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.tools import SharedToolResult, SharedToolSpec


class RememberPreferenceArgs(BaseModel):
    """Arguments for saving a durable space preference across sessions."""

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
        description="Concise preference value to remember for future turns in this space.",
    )


_REMEMBER_DESCRIPTION = (
    "Save a durable space preference (such as citation style, language, or formatting "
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
        return f"Saved space preference `{saved.key}` = `{saved.value}`."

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
        identity = read_space_identity(config.get("configurable"))
        if identity is None:
            return SharedToolResult(
                tool="remember_preference",
                status="error",
                error="Missing space_id in run configuration.",
            )
        try:
            saved = await memory.put(
                identity.space_id, key=args.key, value=args.value, source="agent"
            )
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


__all__ = [
    "RememberPreferenceArgs",
    "create_remember_preference_tool",
    "remember_preference_tool",
]
