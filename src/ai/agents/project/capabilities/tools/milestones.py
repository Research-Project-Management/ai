"""Project milestone read and write tools (`list_milestones`, `create_milestone`, `update_milestone`)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.project.adapters.gateway.transport import encode_seg
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_irreversible_mutation,
    record_patch_undo,
    record_turn_mutation,
)


class ListMilestonesArgs(BaseModel):
    space_id: str | None = Field(
        default=None, description="Target project ID (defaults to active project)."
    )
    status: Literal["active", "completed", "cancelled"] | None = Field(
        default=None,
        description="Optional milestone status filter.",
    )


class CreateMilestoneArgs(BaseModel):
    name: str = Field(..., min_length=1, max_length=150, description="Milestone display name.")
    space_id: str | None = None
    description: str | None = Field(default=None, description="Optional milestone description.")
    target_date: str | None = Field(default=None, description="Optional target date (YYYY-MM-DD).")
    status: Literal["active", "completed", "cancelled"] | None = Field(
        default=None,
        description="Optional initial status (defaults to 'active').",
    )


class UpdateMilestoneArgs(BaseModel):
    milestone_id: str = Field(..., min_length=1, description="Milestone UUID to update.")
    space_id: str | None = None
    name: str | None = Field(default=None, max_length=150)
    description: str | None = None
    target_date: str | None = Field(
        default=None, description="Target date (YYYY-MM-DD) or empty to clear."
    )
    status: Literal["active", "completed", "cancelled"] | None = None


class LinkMilestoneWorkItemsArgs(BaseModel):
    milestone_id: str = Field(..., min_length=1, description="Milestone UUID.")
    work_item_ids: list[str] = Field(..., min_length=1, description="Work item UUIDs to link.")
    space_id: str | None = None


async def handle_list_milestones(
    runtime: ProjectToolRuntime, args: ListMilestonesArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="list_milestones", status="error", error=err)
    milestones = await runtime.gateway.planning.list_milestones(pid, status=args.status)
    return ProjectToolResult(
        tool="list_milestones",
        status="ok",
        data={"space_id": pid, "count": len(milestones), "milestones": milestones},
    )


async def handle_create_milestone(
    runtime: ProjectToolRuntime, args: CreateMilestoneArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="create_milestone", status="error", error=err)
    created = await runtime.gateway.planning.create_milestone(
        pid,
        name=args.name,
        description=args.description,
        target_date=args.target_date,
        status=args.status,
    )
    mid = str(created.get("id") or "").strip()
    if mid:
        record_turn_mutation(
            MutationRecord(
                tool="create_milestone",
                entity_type="milestone",
                entity_id=mid,
                label=str(created.get("name") or args.name),
                undo_method="DELETE",
                undo_path=f"/api/v1/spaces/{encode_seg(pid)}/milestones/{encode_seg(mid)}",
            )
        )
    return ProjectToolResult(tool="create_milestone", status="ok", data={"milestone": created})


async def handle_update_milestone(
    runtime: ProjectToolRuntime, args: UpdateMilestoneArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="update_milestone", status="error", error=err)
    before: dict[str, Any] | None = None
    if is_turn_journal_bound():
        milestones = await runtime.gateway.planning.list_milestones(pid)
        before = next(
            (item for item in milestones if str(item.get("id") or "") == args.milestone_id),
            None,
        )
    updated = await runtime.gateway.planning.update_milestone(
        pid,
        args.milestone_id,
        name=args.name,
        description=args.description,
        target_date=args.target_date,
        status=args.status,
    )
    if before is not None:
        before_state: dict[str, Any] = {}
        if args.name is not None:
            before_state["name"] = before.get("name")
        if args.description is not None:
            before_state["description"] = before.get("description")
        if args.target_date is not None:
            before_state["targetDate"] = before.get("targetDate")
        if args.status is not None:
            before_state["status"] = before.get("status")
        if before_state:
            record_patch_undo(
                tool="update_milestone",
                entity_type="milestone",
                entity_id=args.milestone_id,
                label=str(updated.get("name") or args.milestone_id),
                path=(
                    f"/api/v1/spaces/{encode_seg(pid)}/milestones/"
                    f"{encode_seg(args.milestone_id)}"
                ),
                before_state=before_state,
                method="PATCH",
            )
    else:
        record_irreversible_mutation(
            tool="update_milestone",
            entity_type="milestone",
            entity_id=args.milestone_id,
            label=str(updated.get("name") or args.milestone_id),
            agent="project",
        )
    return ProjectToolResult(tool="update_milestone", status="ok", data={"milestone": updated})


async def handle_link_milestone_work_items(
    runtime: ProjectToolRuntime, args: LinkMilestoneWorkItemsArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="link_milestone_work_items", status="error", error=err)
    result = await runtime.gateway.planning.link_milestone_work_items(
        pid, args.milestone_id, work_item_ids=args.work_item_ids
    )
    record_irreversible_mutation(
        tool="link_milestone_work_items",
        entity_type="milestone",
        entity_id=args.milestone_id,
        label=args.milestone_id,
        agent="project",
    )
    return ProjectToolResult(tool="link_milestone_work_items", status="ok", data={"result": result})


def _confirm_create_milestone(args: dict[str, Any]) -> str:
    return f"Create milestone `{args.get('name') or ''}`"


def _confirm_update_milestone(args: dict[str, Any]) -> str:
    return f"Update milestone `{args.get('milestone_id') or ''}`"


def _confirm_link_milestone(args: dict[str, Any]) -> str:
    count = len(args.get("work_item_ids") or [])
    return f"Link {count} work item(s) to milestone `{args.get('milestone_id') or ''}`"


def build_milestone_tools() -> tuple[ProjectToolSpec, ...]:
    """Build milestone read and write commands."""
    return (
        ProjectToolSpec(
            name="list_milestones",
            description="List milestones and completion progress for a project.",
            args_schema=ListMilestonesArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_milestones,
        ),
        ProjectToolSpec(
            name="create_milestone",
            description="Create a new milestone with optional target date and description.",
            args_schema=CreateMilestoneArgs,
            risk_tier="write",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_create_milestone,
            describe_confirmation=_confirm_create_milestone,
        ),
        ProjectToolSpec(
            name="update_milestone",
            description="Update a milestone's name, description, target date, or status.",
            args_schema=UpdateMilestoneArgs,
            risk_tier="write",
            undo_policy="conditional",
            idempotent=True,
            handler=handle_update_milestone,
            describe_confirmation=_confirm_update_milestone,
        ),
        ProjectToolSpec(
            name="link_milestone_work_items",
            description="Link one or more work items to a project milestone.",
            args_schema=LinkMilestoneWorkItemsArgs,
            risk_tier="write",
            undo_policy="irreversible",
            idempotent=True,
            handler=handle_link_milestone_work_items,
            describe_confirmation=_confirm_link_milestone,
        ),
    )
