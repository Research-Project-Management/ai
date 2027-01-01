"""Spill-safe read-only Work Item commands (`list_work_items`, `get_my_work_items`, `get_work_item`)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from typing import Any, Final, Literal

from pydantic import BaseModel, Field

from ai.agents.project.adapters.gateway.contracts import WorkItemSummary
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.agents.project.domain.analytics.widget_builder import (
    build_work_item_overview_widget,
)

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_MAX_PAYLOAD_CHARS: Final[int] = 6_800


def build_state_priority_matrix(
    items: Sequence[WorkItemSummary],
) -> dict[str, dict[str, int]]:
    """Build compact `StateGroup × Priority` count matrix across work items."""
    matrix: dict[str, dict[str, int]] = {}
    for w in items:
        group = w.state_group or (
            "completed" if w.completed else (w.state_name.lower() if w.state_name else "unstarted")
        )
        prio = w.priority or "none"
        bucket = matrix.setdefault(group, {})
        bucket[prio] = bucket.get(prio, 0) + 1
    return matrix


def _compact_dict_row(
    w: WorkItemSummary, *, title_cap: int = 64, include_labels: bool = True
) -> dict[str, Any]:
    """Project a single work item omitting `description` and redundant ID arrays."""
    row: dict[str, Any] = {
        "id": w.identifier or w.id,
        "title": w.title[:title_cap],
    }
    if w.identifier and w.id and w.identifier != w.id and title_cap >= 48:
        row["work_item_id"] = w.id
    state = w.state_name or w.state_group
    if state:
        row["state"] = state[:24]
    if w.priority and w.priority != "none":
        row["priority"] = w.priority
    assignee = w.assignee_name or (w.assignee_names[0] if w.assignee_names else "")
    if assignee:
        row["assignee"] = assignee[:24]
    if w.due_date:
        row["due_date"] = w.due_date[:10]
    if w.is_overdue and not w.completed:
        row["is_overdue"] = True
    if w.completed:
        row["completed"] = True
    if include_labels and w.labels:
        row["labels"] = list(w.labels[:3])
    return row


def _compact_pipe_row(w: WorkItemSummary, *, row_budget: int) -> str:
    """Project ultra-compact `id|state|priority|assignee|due|title` row for dense N<=100 lists."""
    ref = w.identifier or w.id
    state = (w.state_group or w.state_name or ("done" if w.completed else "open"))[:10]
    prio = w.priority if w.priority and w.priority != "none" else "-"
    assignee = (w.assignee_name or (w.assignee_names[0] if w.assignee_names else ""))[:10]
    due = (
        f"{w.due_date[:10]}{'!' if w.is_overdue and not w.completed else ''}"
        if w.due_date
        else ("OVERDUE" if w.is_overdue and not w.completed else "")
    )
    prefix = f"{ref}|{state}|{prio}|{assignee}|{due}|"
    avail_title = max(8, row_budget - len(prefix) - 4)
    clean_title = w.title.replace("|", "/").replace("\n", " ").strip()[:avail_title]
    return f"{prefix}{clean_title}"


def project_compact_work_items(
    items: Sequence[WorkItemSummary],
    *,
    base_envelope: dict[str, Any] | None = None,
) -> tuple[list[Any], str | None]:
    """Project spill-safe compact rows guaranteed to serialize strictly `< 6,800` chars."""
    if not items:
        return [], None

    envelope = dict(base_envelope or {})
    for title_cap, inc_labels in ((64, True), (36, False)):
        dict_rows = [
            _compact_dict_row(w, title_cap=title_cap, include_labels=inc_labels) for w in items
        ]
        probe = {**envelope, "work_items": dict_rows}
        if len(json.dumps(probe, ensure_ascii=False)) < _MAX_PAYLOAD_CHARS:
            return dict_rows, None

    schema = "id|state|priority|assignee|due_date|title"
    header_chars = len(
        json.dumps({**envelope, "row_schema": schema, "work_items": []}, ensure_ascii=False)
    )
    per_row_budget = max(46, (_MAX_PAYLOAD_CHARS - header_chars - 120) // max(1, len(items)))
    pipe_rows = [_compact_pipe_row(w, row_budget=per_row_budget) for w in items]
    return pipe_rows, schema


class ListWorkItemsArgs(BaseModel):
    space_id: str | None = Field(
        default=None,
        description="Target project ID or name (defaults to active project).",
    )
    state: str | None = Field(
        default=None,
        description="Optional Kanban column name, group (started/completed/...), or ID.",
    )
    assignee: str | None = Field(
        default=None,
        description="Optional assignee name, email, or user ID.",
    )
    label: str | None = Field(default=None, description="Optional label name or ID.")
    priority: Literal["urgent", "high", "medium", "low", "none"] | None = None
    completed: bool | None = None
    due_date: str | None = Field(
        default=None,
        description=(
            "Optional due-date filter: 'today', 'this_week', 'this_month', 'overdue', "
            "'YYYY-MM-DD', or range 'YYYY-MM-DD..YYYY-MM-DD'."
        ),
    )
    created_at: str | None = Field(
        default=None,
        description=(
            "Optional creation date filter: 'today', 'this_week', 'this_month', 'this_year', "
            "'YYYY-MM-DD', or range 'YYYY-MM-DD..YYYY-MM-DD'."
        ),
    )
    updated_at: str | None = Field(
        default=None,
        description=(
            "Optional update date filter for 3m-2y historical queries: 'this_week', 'this_month', "
            "'this_year', 'YYYY-MM-DD', or range 'YYYY-MM-DD..YYYY-MM-DD'."
        ),
    )
    milestone_id: str | None = Field(default=None, description="Optional milestone UUID filter.")
    search: str = ""
    limit: int = Field(default=40, ge=1, le=100)


class GetMyWorkItemsArgs(BaseModel):
    space_id: str | None = Field(
        default=None,
        description="Optional project filter (defaults to all projects when omitted).",
    )
    relation: Literal["assigned", "created", "subscribed", "all"] = "assigned"
    limit: int = Field(default=40, ge=1, le=100)


class GetWorkItemArgs(BaseModel):
    work_item_id: str = Field(
        ...,
        min_length=1,
        description="Work item UUID or identifier (e.g. 'FLUX-42').",
    )
    include_comments: bool = True
    include_history: bool = Field(
        default=False,
        description=(
            "Set True to fetch field-by-field audit changelog (who changed status, assignee, "
            "or deadline and when) for this specific work item."
        ),
    )


async def handle_list_work_items(
    runtime: ProjectToolRuntime, args: ListWorkItemsArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="list_work_items", status="error", error=err)

    async def _noop_id() -> tuple[str | None, str | None]:
        return None, None

    async def _resolve_label_id(label: str) -> tuple[str | None, str | None]:
        lb_res = await runtime.resolve_label(pid, label)
        if not lb_res.ok or lb_res.match is None:
            return None, lb_res.error
        return lb_res.match.id, None

    async def _resolve_assignee(raw_assignee: str) -> tuple[str | None, str | None]:
        cleaned = raw_assignee.strip()
        if _UUID_RE.match(cleaned):
            return cleaned, None
        return await runtime.resolve_member_id(pid, cleaned)

    (column_id, st_err), (assignee_id, mem_err), (label_id, lb_err) = await asyncio.gather(
        runtime.resolve_state_id(pid, args.state) if args.state else _noop_id(),
        _resolve_assignee(args.assignee) if args.assignee else _noop_id(),
        _resolve_label_id(args.label) if args.label else _noop_id(),
    )
    if st_err:
        return ProjectToolResult(tool="list_work_items", status="error", error=st_err)
    if mem_err:
        return ProjectToolResult(tool="list_work_items", status="error", error=mem_err)
    if lb_err:
        return ProjectToolResult(tool="list_work_items", status="error", error=lb_err)

    items, total_matching = await runtime.gateway.work_items.list_work_items(
        pid,
        column_id=column_id,
        priority=args.priority,
        assignee_id=assignee_id,
        label=label_id,
        completed=args.completed,
        due_date=args.due_date,
        created_at=args.created_at,
        updated_at=args.updated_at,
        milestone_id=args.milestone_id,
        search=args.search,
        limit=args.limit,
    )
    if items:
        runtime.add_widget(build_work_item_overview_widget(items, title="Work Items Overview"))

    envelope: dict[str, Any] = {
        "space_id": pid,
        "total": total_matching,
        "returned": len(items),
        "truncated": total_matching > len(items),
        "state_priority_matrix": build_state_priority_matrix(items),
    }
    rows, row_schema = project_compact_work_items(items, base_envelope=envelope)
    if row_schema is not None:
        envelope["row_schema"] = row_schema
    envelope["work_items"] = rows

    return ProjectToolResult(tool="list_work_items", status="ok", data=envelope)


async def handle_get_my_work_items(
    runtime: ProjectToolRuntime, args: GetMyWorkItemsArgs
) -> ProjectToolResult:
    pid: str | None = None
    if args.space_id:
        pid, err = await runtime.resolve_space_id(args.space_id)
        if err:
            return ProjectToolResult(tool="get_my_work_items", status="error", error=err)
    else:
        pid, err = await runtime.named_project_space()
        if err:
            return ProjectToolResult(tool="get_my_work_items", status="error", error=err)

    all_items = await runtime.gateway.work_items.get_my_work_items(
        space_id=pid,
        relation=args.relation,
    )
    sliced = all_items[: args.limit]
    if sliced:
        runtime.add_widget(build_work_item_overview_widget(sliced, title="My Work Items"))

    envelope: dict[str, Any] = {
        "total": len(all_items),
        "returned": len(sliced),
        "truncated": len(all_items) > len(sliced),
        "relation": args.relation,
        "state_priority_matrix": build_state_priority_matrix(sliced),
    }
    rows, row_schema = project_compact_work_items(sliced, base_envelope=envelope)
    if row_schema is not None:
        envelope["row_schema"] = row_schema
    envelope["work_items"] = rows

    return ProjectToolResult(tool="get_my_work_items", status="ok", data=envelope)


async def handle_get_work_item(
    runtime: ProjectToolRuntime, args: GetWorkItemArgs
) -> ProjectToolResult:
    item = await runtime.gateway.work_items.get_work_item(args.work_item_id)
    target_id = item.id or args.work_item_id

    async def _empty_list() -> list[Any]:
        return []

    comments, history = await asyncio.gather(
        runtime.gateway.work_items.list_comments(target_id)
        if args.include_comments
        else _empty_list(),
        runtime.gateway.planning.get_work_item_history(target_id)
        if args.include_history
        else _empty_list(),
    )
    payload: dict[str, Any] = {
        "work_item": item.model_dump(mode="json"),
        "comments": [c.model_dump(mode="json") for c in comments[:25]],
    }
    if args.include_history:
        payload["history"] = history[:40]
        payload["history_truncated"] = len(history) > 40
    return ProjectToolResult(tool="get_work_item", status="ok", data=payload)


def build_work_item_read_tools() -> tuple[ProjectToolSpec, ...]:
    """Build spill-safe read-only Work Item commands."""
    return (
        ProjectToolSpec(
            name="list_work_items",
            description=(
                "List/filter work items in a project by state, assignee, label, priority, "
                "completion, milestone, or temporal window (`updated_at`, `created_at`, `due_date`)."
            ),
            args_schema=ListWorkItemsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_work_items,
        ),
        ProjectToolSpec(
            name="get_my_work_items",
            description="List work items assigned to, created by, or subscribed by the current user.",
            args_schema=GetMyWorkItemsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_my_work_items,
        ),
        ProjectToolSpec(
            name="get_work_item",
            description=(
                "Inspect full details, description, state, assignee, labels, comments, and "
                "optional `include_history=True` audit changelog of one work item."
            ),
            args_schema=GetWorkItemArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_work_item,
        ),
    )
