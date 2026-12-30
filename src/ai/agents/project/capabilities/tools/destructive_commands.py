"""HITL-gated destructive and project administration commands."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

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


class DeleteWorkItemArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Work item UUID or identifier.")
    mode: Literal["archive", "delete"] = Field(
        default="archive",
        description="Choose 'archive' (soft-archive) or 'delete' (move to trash).",
    )


class UpdateProjectArgs(BaseModel):
    space_id: str | None = Field(
        default=None, description="Target project ID or name (defaults to active project)."
    )
    name: str | None = None
    description: str | None = None
    priority: Literal["urgent", "high", "medium", "low", "none"] | None = None
    start_date: str | None = None
    target_date: str | None = None
    is_archived: bool | None = None

    @model_validator(mode="after")
    def _require_at_least_one_field(self) -> Self:
        if (
            self.name is None
            and self.description is None
            and self.priority is None
            and self.start_date is None
            and self.target_date is None
            and self.is_archived is None
        ):
            raise ValueError(
                "Provide at least one project field to update "
                "(name, description, priority, start_date, target_date, or is_archived)."
            )
        return self


class AddMemberArgs(BaseModel):
    user_id: str = Field(..., min_length=1, description="User UUID to add to the project.")
    role: Literal["coordinator", "contributor", "reviewer"] = "contributor"
    space_id: str | None = None


class UpdateMemberRoleArgs(BaseModel):
    member: str = Field(..., min_length=1, description="Member name, email, or user ID.")
    role: Literal["coordinator", "contributor", "reviewer"]
    space_id: str | None = None


class RemoveMemberArgs(BaseModel):
    member: str = Field(..., min_length=1, description="Member name, email, or user ID to remove.")
    space_id: str | None = None


class DeleteLabelArgs(BaseModel):
    label: str = Field(..., min_length=1, description="Label name or ID to delete.")
    space_id: str | None = None


async def handle_delete_work_item(
    runtime: ProjectToolRuntime, args: DeleteWorkItemArgs
) -> ProjectToolResult:
    if args.mode == "archive":
        item_before = await runtime.gateway.work_items.get_work_item(args.work_item_id)
        space_id = item_before.space_id.strip()
        if not space_id:
            return ProjectToolResult(
                tool="delete_work_item",
                status="error",
                error=f"Work item '{args.work_item_id}' has no canonical space_id.",
            )
        project_id, project_err = await runtime.resolve_project_id(space_id)
        if project_err or not project_id:
            return ProjectToolResult(tool="delete_work_item", status="error", error=project_err)
        item = await runtime.gateway.work_items.archive_work_item(
            args.work_item_id, project_id=project_id
        )
        if item.space_id.strip():
            record_turn_mutation(
                MutationRecord(
                    tool="delete_work_item",
                    agent="project",
                    operation="archive",
                    entity_type="work_item",
                    entity_id=args.work_item_id,
                    space_id=item.space_id,
                    label=item.title or args.work_item_id,
                    undo_method="POST",
                    undo_path=(f"/api/v1/projects/{encode_seg(project_id)}/archives/restore"),
                    undo_body={"workItemIds": [args.work_item_id]},
                )
            )
        else:
            record_irreversible_mutation(
                tool="delete_work_item",
                entity_type="work_item",
                entity_id=args.work_item_id,
                label=item.title or args.work_item_id,
                agent="project",
            )
        return ProjectToolResult(
            tool="delete_work_item",
            status="ok",
            data={"mode": "archive", "work_item": item.model_dump(mode="json")},
        )
    res = await runtime.gateway.work_items.delete_work_item(args.work_item_id)
    record_irreversible_mutation(
        tool="delete_work_item",
        entity_type="work_item",
        entity_id=args.work_item_id,
        label=args.work_item_id,
        agent="project",
    )
    return ProjectToolResult(
        tool="delete_work_item",
        status="ok",
        data={"mode": "delete", "result": res},
    )


async def handle_update_project(
    runtime: ProjectToolRuntime, args: UpdateProjectArgs
) -> ProjectToolResult:
    space_id, err = await runtime.resolve_space_id(args.space_id)
    if err or not space_id:
        return ProjectToolResult(tool="update_project", status="error", error=err)
    project_id, project_err = await runtime.resolve_project_id(space_id)
    if project_err or not project_id:
        return ProjectToolResult(tool="update_project", status="error", error=project_err)
    before = await runtime.gateway.projects.get_project(project_id) if is_turn_journal_bound() else None
    updated = await runtime.gateway.projects.update_project(
        project_id,
        name=args.name,
        description=args.description,
        priority=args.priority,
        start_date=args.start_date,
        target_date=args.target_date,
        is_archived=args.is_archived,
    )
    if before is not None:
        before_state: dict[str, Any] = {}
        if args.name is not None:
            before_state["name"] = before.name
        if args.description is not None:
            before_state["description"] = before.description
        if args.priority is not None:
            before_state["priority"] = before.priority
        if args.start_date is not None:
            before_state["startDate"] = before.start_date
        if args.target_date is not None:
            before_state["targetDate"] = before.target_date
        if args.is_archived is not None:
            before_state["isArchived"] = before.is_archived
        if before_state:
            record_patch_undo(
                tool="update_project",
                entity_type="project",
                entity_id=project_id,
                label=updated.name or project_id,
                path=f"/api/v1/projects/{project_id}",
                before_state=before_state,
                method="PUT",
            )
    elif args.is_archived is not None:
        record_irreversible_mutation(
            tool="update_project",
            entity_type="project",
            entity_id=project_id,
            label=updated.name or project_id,
            agent="project",
        )
    return ProjectToolResult(
        tool="update_project",
        status="ok",
        data={"project": updated.model_dump(mode="json")},
    )


async def handle_add_member(runtime: ProjectToolRuntime, args: AddMemberArgs) -> ProjectToolResult:
    space_id, err = await runtime.resolve_space_id(args.space_id)
    if err or not space_id:
        return ProjectToolResult(tool="add_project_member", status="error", error=err)
    project_id, project_err = await runtime.resolve_project_id(space_id)
    if project_err or not project_id:
        return ProjectToolResult(tool="add_project_member", status="error", error=project_err)
    member = await runtime.gateway.projects.add_member(project_id, user_id=args.user_id, role=args.role)
    runtime.members_by_space.pop(space_id, None)
    record_turn_mutation(
        MutationRecord(
            tool="add_project_member",
            agent="project",
            operation="create",
            entity_type="project_member",
            entity_id=member.user_id or args.user_id,
            label=member.name or args.user_id,
            undo_method="DELETE",
            undo_path=(
                f"/api/v1/projects/{encode_seg(project_id)}/members/"
                f"{encode_seg(member.user_id or args.user_id)}"
            ),
        )
    )
    return ProjectToolResult(
        tool="add_project_member",
        status="ok",
        data={"member": member.model_dump(mode="json")},
    )


async def handle_update_member_role(
    runtime: ProjectToolRuntime, args: UpdateMemberRoleArgs
) -> ProjectToolResult:
    space_id, err = await runtime.resolve_space_id(args.space_id)
    if err or not space_id:
        return ProjectToolResult(tool="update_member_role", status="error", error=err)
    project_id, project_err = await runtime.resolve_project_id(space_id)
    if project_err or not project_id:
        return ProjectToolResult(tool="update_member_role", status="error", error=project_err)

    member_id, mem_err = await runtime.resolve_member_id(space_id, args.member)
    if mem_err or not member_id:
        return ProjectToolResult(tool="update_member_role", status="error", error=mem_err)

    before_member = None
    if is_turn_journal_bound():
        before_member = next(
            (member for member in await runtime.get_members(space_id) if member.user_id == member_id),
            None,
        )
    updated = await runtime.gateway.projects.update_member_role(project_id, member_id, role=args.role)
    runtime.members_by_space.pop(space_id, None)
    if before_member is not None:
        record_patch_undo(
            tool="update_member_role",
            entity_type="project_member",
            entity_id=member_id,
            label=before_member.name or member_id,
            path=f"/api/v1/projects/{encode_seg(project_id)}/members/{encode_seg(member_id)}",
            before_state={"role": before_member.role},
            method="PUT",
        )
    else:
        record_irreversible_mutation(
            tool="update_member_role",
            entity_type="project_member",
            entity_id=member_id,
            label=member_id,
            agent="project",
        )
    return ProjectToolResult(
        tool="update_member_role",
        status="ok",
        data={"member": updated.model_dump(mode="json")},
    )


async def handle_remove_member(
    runtime: ProjectToolRuntime, args: RemoveMemberArgs
) -> ProjectToolResult:
    space_id, err = await runtime.resolve_space_id(args.space_id)
    if err or not space_id:
        return ProjectToolResult(tool="remove_project_member", status="error", error=err)
    project_id, project_err = await runtime.resolve_project_id(space_id)
    if project_err or not project_id:
        return ProjectToolResult(tool="remove_project_member", status="error", error=project_err)

    mem_res = await runtime.resolve_member(space_id, args.member)
    if not mem_res.ok or mem_res.match is None:
        return ProjectToolResult(tool="remove_project_member", status="error", error=mem_res.error)

    member_before = next(
        (member for member in await runtime.get_members(space_id) if member.user_id == mem_res.match.id),
        None,
    )
    res = await runtime.gateway.projects.remove_member(project_id, mem_res.match.id)
    runtime.members_by_space.pop(space_id, None)
    record_turn_mutation(
        MutationRecord(
            tool="remove_project_member",
            agent="project",
            operation="delete",
            entity_type="project_member",
            entity_id=mem_res.match.id,
            label=mem_res.match.label,
            undo_method="POST",
            undo_path=f"/api/v1/projects/{encode_seg(project_id)}/members",
            undo_body={
                "userId": mem_res.match.id,
                "role": member_before.role if member_before is not None else "contributor",
            },
        )
    )
    return ProjectToolResult(
        tool="remove_project_member",
        status="ok",
        data={"removed_user_id": mem_res.match.id, "removed_name": mem_res.match.label, **res},
    )


async def handle_delete_label(
    runtime: ProjectToolRuntime, args: DeleteLabelArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="delete_label", status="error", error=err)

    lb_res = await runtime.resolve_label(pid, args.label)
    if not lb_res.ok or lb_res.match is None:
        return ProjectToolResult(tool="delete_label", status="error", error=lb_res.error)

    res = await runtime.gateway.projects.delete_label(pid, lb_res.match.id)
    runtime.labels_by_space.pop(pid, None)
    record_irreversible_mutation(
        tool="delete_label",
        entity_type="label",
        entity_id=lb_res.match.id,
        label=lb_res.match.label,
        agent="project",
    )
    return ProjectToolResult(
        tool="delete_label",
        status="ok",
        data={"deleted_label_id": lb_res.match.id, "deleted_label": lb_res.match.label, **res},
    )


def _confirm_delete_work_item(args: dict[str, Any]) -> str:
    mode = str(args.get("mode") or "archive")
    verb = "Archive" if mode == "archive" else "Delete"
    return f"{verb} work item `{args.get('work_item_id') or ''}`"


def _confirm_update_project(args: dict[str, Any]) -> str:
    target = args.get("space_id") or "active project"
    return f"Update project settings for `{target}`"


def _confirm_add_member(args: dict[str, Any]) -> str:
    return f"Add user `{args.get('user_id') or ''}` as `{args.get('role') or 'contributor'}`"


def _confirm_update_role(args: dict[str, Any]) -> str:
    return f"Change role of `{args.get('member') or ''}` to `{args.get('role') or ''}`"


def _confirm_remove_member(args: dict[str, Any]) -> str:
    return f"Remove member `{args.get('member') or ''}` from project and unassign their items"


def _confirm_delete_label(args: dict[str, Any]) -> str:
    return f"Delete label `{args.get('label') or ''}` from project"


def build_destructive_tools() -> tuple[ProjectToolSpec, ...]:
    """Build HITL-gated destructive and project administration tools."""
    return (
        ProjectToolSpec(
            name="delete_work_item",
            description="HITL-gated destructive action: archive or delete a work item.",
            args_schema=DeleteWorkItemArgs,
            risk_tier="destructive",
            undo_policy="irreversible",
            idempotent=False,
            handler=handle_delete_work_item,
            describe_confirmation=_confirm_delete_work_item,
        ),
        ProjectToolSpec(
            name="update_project",
            description=(
                "HITL-gated admin action: update project name, description, priority, dates, or archive."
            ),
            args_schema=UpdateProjectArgs,
            risk_tier="destructive",
            undo_policy="conditional",
            idempotent=False,
            handler=handle_update_project,
            describe_confirmation=_confirm_update_project,
        ),
        ProjectToolSpec(
            name="add_project_member",
            description="HITL-gated admin action: add a user to the project with a specified role.",
            args_schema=AddMemberArgs,
            risk_tier="destructive",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_add_member,
            describe_confirmation=_confirm_add_member,
        ),
        ProjectToolSpec(
            name="update_member_role",
            description="HITL-gated admin action: change a project member's role.",
            args_schema=UpdateMemberRoleArgs,
            risk_tier="destructive",
            undo_policy="conditional",
            idempotent=False,
            handler=handle_update_member_role,
            describe_confirmation=_confirm_update_role,
        ),
        ProjectToolSpec(
            name="remove_project_member",
            description=(
                "HITL-gated destructive action: remove a member from the project (unassigns their items)."
            ),
            args_schema=RemoveMemberArgs,
            risk_tier="destructive",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_remove_member,
            describe_confirmation=_confirm_remove_member,
        ),
        ProjectToolSpec(
            name="delete_label",
            description="HITL-gated destructive action: delete a label and detach it from work items.",
            args_schema=DeleteLabelArgs,
            risk_tier="destructive",
            undo_policy="irreversible",
            idempotent=False,
            handler=handle_delete_label,
            describe_confirmation=_confirm_delete_label,
        ),
    )
