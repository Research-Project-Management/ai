"""Work item write tools (`create_work_item`, `update_work_item`, `assign_work_item`)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.project.adapters.gateway.contracts import (
    ProjectGatewayError,
    WorkItemSummary,
)
from ai.agents.project.adapters.gateway.transport import work_item_route
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_patch_undo,
    record_turn_mutation,
)


class CreateWorkItemArgs(BaseModel):
    title: str = Field(..., min_length=1, max_length=300, description="Work item title.")
    space_id: str | None = Field(
        default=None, description="Target project ID or name (defaults to active project)."
    )
    description: str | None = Field(default=None, description="Optional detailed description.")
    state: str | None = Field(
        default=None,
        description="Optional Kanban column name, group (backlog/started/...), or state ID.",
    )
    assignee: str | None = Field(
        default=None,
        description="Optional assignee name, email, or user ID.",
    )
    priority: Literal["urgent", "high", "medium", "low", "none"] | None = None
    due_date: str | None = Field(default=None, description="Optional ISO date/datetime.")
    start_date: str | None = Field(default=None, description="Optional ISO date/datetime.")
    labels: list[str] = Field(default_factory=list, description="Optional label names or IDs.")
    parent_work_item_id: str | None = Field(
        default=None, description="Optional parent work item UUID."
    )


class UpdateWorkItemArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Work item UUID or identifier.")
    space_id: str | None = Field(
        default=None,
        description="Optional project ID/name used to resolve state/assignee names.",
    )
    title: str | None = None
    description: str | None = None
    state: str | None = Field(
        default=None,
        description="Move work item to another Kanban column name, group, or state ID.",
    )
    assignee: str | None = Field(
        default=None, description="Reassign by member name, email, or user ID."
    )
    clear_assignee: bool = Field(default=False, description="Set true to unassign the work item.")
    priority: Literal["urgent", "high", "medium", "low", "none"] | None = None
    due_date: str | None = None
    start_date: str | None = None
    completed: bool | None = None
    labels: list[str] | None = Field(
        default=None, description="Replace labels by list of label names or IDs."
    )


class AssignWorkItemArgs(BaseModel):
    work_item_id: str = Field(..., min_length=1, description="Work item UUID or identifier.")
    assignee: str | None = Field(
        default=None,
        description="Assignee name/email/user ID; omit or null to unassign.",
    )
    space_id: str | None = None


async def _resolve_work_item_project(
    runtime: ProjectToolRuntime,
    work_item_id: str,
    explicit_project: str | None,
    *,
    existing_item: WorkItemSummary | None = None,
) -> tuple[str | None, str | None]:
    if explicit_project or runtime.scope.space_id:
        return await runtime.resolve_space_id(explicit_project)
    item = existing_item or await runtime.gateway.work_items.get_work_item(work_item_id)
    if item.space_id:
        return item.space_id, None
    return await runtime.resolve_space_id(None)


async def _noop_id() -> tuple[str | None, str | None]:
    return None, None


async def _noop_labels() -> tuple[list[str], list[str]]:
    return [], []


async def handle_create_work_item(
    runtime: ProjectToolRuntime, args: CreateWorkItemArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="create_work_item", status="error", error=err)

    (
        (column_id, st_err),
        (assignee_id, mem_err),
        (label_ids, raw_label_names),
    ) = await asyncio.gather(
        runtime.resolve_state_id(pid, args.state) if args.state else _noop_id(),
        runtime.resolve_member_id(pid, args.assignee) if args.assignee else _noop_id(),
        runtime.resolve_label_ids(pid, args.labels) if args.labels else _noop_labels(),
    )
    if st_err:
        return ProjectToolResult(tool="create_work_item", status="error", error=st_err)
    if mem_err:
        return ProjectToolResult(tool="create_work_item", status="error", error=mem_err)

    created = await runtime.gateway.work_items.create_work_item(
        pid,
        title=args.title,
        description=args.description,
        column_id=column_id,
        assignee_id=assignee_id,
        priority=args.priority,
        due_date=args.due_date,
        start_date=args.start_date,
        label_ids=label_ids,
        labels=raw_label_names,
        parent_work_item_id=args.parent_work_item_id,
    )
    if created.id.strip():
        record_turn_mutation(
            MutationRecord(
                tool="create_work_item",
                entity_type="work_item",
                entity_id=created.id,
                label=created.title or args.title,
                undo_method="DELETE",
                undo_path=work_item_route(created.id),
            )
        )
    return ProjectToolResult(
        tool="create_work_item",
        status="ok",
        data={"work_item": created.model_dump(mode="json")},
    )


async def _safe_get_work_item(
    runtime: ProjectToolRuntime, work_item_id: str
) -> WorkItemSummary | None:
    try:
        return await runtime.gateway.work_items.get_work_item(work_item_id)
    except (ProjectGatewayError, TimeoutError, OSError):
        # Best-effort snapshot for undo journal; caller proceeds without undo if unavailable.
        return None


def _work_item_before_state(before: WorkItemSummary, args: UpdateWorkItemArgs) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    if args.title is not None:
        snap["title"] = before.title
    if args.description is not None:
        snap["description"] = before.description
    if args.state is not None and before.column_id is not None:
        snap["columnId"] = before.column_id
    if args.assignee is not None or args.clear_assignee:
        snap["assigneeId"] = before.assignee_id
    if args.priority is not None:
        snap["priority"] = before.priority
    if args.due_date is not None:
        snap["dueDate"] = before.due_date
    if args.start_date is not None:
        snap["startDate"] = before.start_date
    if args.completed is not None:
        snap["completed"] = before.completed
    if args.labels is not None:
        snap["labelIds"] = list(before.label_ids)
    return snap


async def handle_update_work_item(
    runtime: ProjectToolRuntime, args: UpdateWorkItemArgs
) -> ProjectToolResult:
    column_id: str | None = None
    assignee_id: str | None = None
    label_ids: list[str] | None = None
    label_names: list[str] | None = None

    before: WorkItemSummary | None = None
    if is_turn_journal_bound():
        before = await _safe_get_work_item(runtime, args.work_item_id)

    needs_project = bool(args.state or args.assignee or args.labels is not None)
    pid: str | None = None
    if needs_project:
        pid, err = await _resolve_work_item_project(
            runtime, args.work_item_id, args.space_id, existing_item=before
        )
        if err or not pid:
            return ProjectToolResult(tool="update_work_item", status="error", error=err)

    effective_label_ids: list[str] | None = None
    effective_label_names: list[str] | None = None
    if pid:
        (
            (column_id, st_err),
            (assignee_id, mem_err),
            (label_ids, label_names),
        ) = await asyncio.gather(
            runtime.resolve_state_id(pid, args.state) if args.state else _noop_id(),
            runtime.resolve_member_id(pid, args.assignee) if args.assignee else _noop_id(),
            runtime.resolve_label_ids(pid, args.labels)
            if args.labels is not None
            else _noop_labels(),
        )
        if st_err:
            return ProjectToolResult(tool="update_work_item", status="error", error=st_err)
        if mem_err:
            return ProjectToolResult(tool="update_work_item", status="error", error=mem_err)
        if args.labels is not None:
            if not args.labels:
                effective_label_ids = []
            else:
                effective_label_ids = label_ids if label_ids else None
                effective_label_names = label_names if label_names else None

    updated = await runtime.gateway.work_items.update_work_item(
        args.work_item_id,
        title=args.title,
        description=args.description,
        column_id=column_id,
        assignee_id=assignee_id,
        clear_assignee=args.clear_assignee,
        priority=args.priority,
        due_date=args.due_date,
        start_date=args.start_date,
        completed=args.completed,
        label_ids=effective_label_ids,
        labels=effective_label_names,
    )
    if before is not None and updated.id.strip():
        before_state = _work_item_before_state(before, args)
        if before_state:
            record_patch_undo(
                tool="update_work_item",
                entity_type="work_item",
                entity_id=updated.id,
                label=updated.title or args.title or args.work_item_id,
                path=work_item_route(updated.id),
                before_state=before_state,
                method="PUT",
            )
    return ProjectToolResult(
        tool="update_work_item",
        status="ok",
        data={"work_item": updated.model_dump(mode="json")},
    )


async def handle_assign_work_item(
    runtime: ProjectToolRuntime, args: AssignWorkItemArgs
) -> ProjectToolResult:
    pid, err = await _resolve_work_item_project(runtime, args.work_item_id, args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="assign_work_item", status="error", error=err)

    assignee_id: str | None = None
    if args.assignee and args.assignee.strip():
        assignee_id, mem_err = await runtime.resolve_member_id(pid, args.assignee)
        if mem_err:
            return ProjectToolResult(tool="assign_work_item", status="error", error=mem_err)

    res = await runtime.gateway.work_items.assign_work_item(
        pid,
        args.work_item_id,
        assignee_id=assignee_id,
    )
    return ProjectToolResult(tool="assign_work_item", status="ok", data=res)


def _confirm_create_work_item(args: dict[str, Any]) -> str:
    return f"Create work item `{args.get('title') or 'Untitled'}`"


def _confirm_update_work_item(args: dict[str, Any]) -> str:
    return f"Update work item `{args.get('work_item_id') or ''}`"


def _confirm_assign_work_item(args: dict[str, Any]) -> str:
    target = args.get("assignee") or "unassigned"
    return f"Assign work item `{args.get('work_item_id') or ''}` to `{target}`"


def build_work_item_write_tools() -> tuple[ProjectToolSpec, ...]:
    """Build reversible work-item write commands."""
    return (
        ProjectToolSpec(
            name="create_work_item",
            description=(
                "Create a new work item in a project (resolves state column, assignee name, "
                "and labels automatically)."
            ),
            args_schema=CreateWorkItemArgs,
            risk_tier="write",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_create_work_item,
            describe_confirmation=_confirm_create_work_item,
        ),
        ProjectToolSpec(
            name="update_work_item",
            description=(
                "Update work item fields or move its Kanban column (`state`), priority, due date, "
                "labels, or completion status."
            ),
            args_schema=UpdateWorkItemArgs,
            risk_tier="write",
            undo_policy="conditional",
            idempotent=False,
            handler=handle_update_work_item,
            describe_confirmation=_confirm_update_work_item,
        ),
        ProjectToolSpec(
            name="assign_work_item",
            description="Assign or unassign a work item using member name, email, or user ID.",
            args_schema=AssignWorkItemArgs,
            risk_tier="write",
            undo_policy="irreversible",
            idempotent=False,
            handler=handle_assign_work_item,
            describe_confirmation=_confirm_assign_work_item,
        ),
    )
