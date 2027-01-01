"""Orchestrator-owned progress tools and checklist event publishing."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, field_validator

from ai.agent_runtime.workflow.events import TODO_UPDATED, LangGraphToolEvents
from ai.shared.contracts.interaction import (
    TodoItem,
    coerce_todo_items,
    validate_todo_list,
)
from ai.shared.contracts.tools import SharedToolResult, SharedToolSpec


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


__all__ = ["TodoWriteArgs", "publish_validated_todos", "todo_write_tool"]
