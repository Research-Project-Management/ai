"""HITL-gated page creation tool."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ai.agents.editor.adapters.gateway.doc_mapping import extract_created_page_id
from ai.agents.editor.adapters.gateway.scope_routes import editor_page_route
from ai.agents.editor.capabilities.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)
from ai.shared.resilience.mutations import MutationRecord, record_turn_mutation


class CreatePageArgs(BaseModel):
    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Title of the new LaTeX Page / academic article.",
    )
    description: str | None = Field(
        default=None,
        description="Optional short abstract or description of the new page.",
    )
    content: str | None = Field(
        default=None,
        description="Optional initial LaTeX source content; omit to scaffold starter LaTeX.",
    )
    template_type: Literal["blank", "example"] | None = Field(
        default=None,
        description="Optional backend template key ('blank' or 'example').",
    )

    @field_validator("template_type", mode="before")
    @classmethod
    def _coerce_template_type(_cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().lower()
            if not cleaned:
                return None
            if cleaned == "article":
                return "example"
            return cleaned
        return value


async def handle_create_page(
    runtime: EditorToolRuntime,
    args: CreatePageArgs,
) -> EditorToolResult:
    created = await runtime.gateway.create_page(
        runtime.scope,
        title=args.title,
        description=args.description,
        content=args.content,
        template_type=args.template_type,
    )
    page_id = extract_created_page_id(created)
    if page_id:
        record_turn_mutation(
            MutationRecord(
                tool="create_page",
                entity_type="page",
                entity_id=page_id,
                label=args.title,
                undo_method="DELETE",
                undo_path=editor_page_route(runtime.scope.space_id, page_id),
            )
        )
    return EditorToolResult(tool="create_page", status="ok", data=created)


def _confirm_create_page(args: dict[str, Any]) -> str:
    title = str(args.get("title") or "Untitled Page")
    return f"Create new Page `{title}`"


def build_page_write_tools() -> tuple[EditorToolSpec, ...]:
    """Build HITL-gated page creation tools."""
    return (
        EditorToolSpec(
            name="create_page",
            description=(
                "HITL-gated write: create/initialize a new LaTeX Page / academic article in the active "
                "space (works even when no existing page is currently open)."
            ),
            args_schema=CreatePageArgs,
            risk_tier="write",
            idempotent=False,
            handler=handle_create_page,
            describe_confirmation=_confirm_create_page,
        ),
    )
