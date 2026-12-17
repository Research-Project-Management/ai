"""Project label write tool (`create_label`)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ai.agents.project.adapters.gateway.transport import project_label_route
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.shared.resilience.mutations import MutationRecord, record_turn_mutation


class CreateLabelArgs(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="Label name.")
    space_id: str | None = None
    color: str | None = Field(default=None, description="Optional hex color (e.g. '#3b82f6').")
    description: str | None = None


async def handle_create_label(
    runtime: ProjectToolRuntime, args: CreateLabelArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="create_label", status="error", error=err)

    label = await runtime.gateway.projects.create_label(
        pid,
        name=args.name,
        color=args.color,
        description=args.description,
    )
    if label.id.strip():
        record_turn_mutation(
            MutationRecord(
                tool="create_label",
                entity_type="label",
                entity_id=label.id,
                label=label.name or args.name,
                undo_method="DELETE",
                undo_path=project_label_route(pid, label.id),
            )
        )
    cached = runtime.labels_by_space.get(pid)
    if cached is not None:
        cached.append(label)
    return ProjectToolResult(
        tool="create_label",
        status="ok",
        data={"label": label.model_dump(mode="json")},
    )


def _confirm_create_label(args: dict[str, Any]) -> str:
    return f"Create label `{args.get('name') or ''}`"


def build_label_write_tools() -> tuple[ProjectToolSpec, ...]:
    """Build reversible label write commands."""
    return (
        ProjectToolSpec(
            name="create_label",
            description="Create a new work-item label in a project.",
            args_schema=CreateLabelArgs,
            risk_tier="write",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_create_label,
            describe_confirmation=_confirm_create_label,
        ),
    )
