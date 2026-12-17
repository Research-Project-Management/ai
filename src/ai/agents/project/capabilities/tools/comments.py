"""Work item comment write tool (`add_work_item_comment`)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ai.agents.project.adapters.gateway.transport import work_item_comment_route
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.shared.resilience.mutations import MutationRecord, record_turn_mutation


class AddCommentArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Work item UUID or identifier.")
    content: str = Field(..., min_length=1, description="Markdown/text comment body.")
    space_id: str | None = None


async def handle_add_comment(
    runtime: ProjectToolRuntime, args: AddCommentArgs
) -> ProjectToolResult:
    pid = runtime.scope.space_id
    if args.space_id:
        pid, err = await runtime.resolve_space_id(args.space_id)
        if err:
            return ProjectToolResult(tool="add_work_item_comment", status="error", error=err)

    comment = await runtime.gateway.work_items.add_comment(
        args.work_item_id,
        content=args.content,
        space_id=pid,
    )
    if comment.id.strip():
        record_turn_mutation(
            MutationRecord(
                tool="add_work_item_comment",
                entity_type="comment",
                entity_id=comment.id,
                label=args.content[:40],
                undo_method="DELETE",
                undo_path=work_item_comment_route(comment.id),
            )
        )
    return ProjectToolResult(
        tool="add_work_item_comment",
        status="ok",
        data={"comment": comment.model_dump(mode="json")},
    )


def _confirm_add_comment(args: dict[str, Any]) -> str:
    return f"Post comment on work item `{args.get('work_item_id') or ''}`"


def build_comment_write_tools() -> tuple[ProjectToolSpec, ...]:
    """Build reversible comment write commands."""
    return (
        ProjectToolSpec(
            name="add_work_item_comment",
            description="Post a discussion comment on a work item.",
            args_schema=AddCommentArgs,
            risk_tier="write",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_add_comment,
            describe_confirmation=_confirm_add_comment,
        ),
    )
