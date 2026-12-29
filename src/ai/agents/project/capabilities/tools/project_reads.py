"""Read-only Project, Overview, Member, Label, and Activity commands."""

from __future__ import annotations

import asyncio
import re
from typing import Literal

from pydantic import BaseModel, Field

from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


class ProjectRefArgs(BaseModel):
    space_id: str | None = Field(
        default=None,
        description="Project ID, identifier, or name (defaults to active project).",
    )


class ListProjectsArgs(BaseModel):
    project_type: Literal["created", "shared", "all"] = "all"
    search: str = Field(default="", description="Optional name/identifier search filter.")
    priority: str | None = Field(default=None, description="Optional urgent/high/medium/low/none.")
    is_archived: bool | None = None


class ListMembersArgs(BaseModel):
    space_id: str | None = None
    role: Literal["owner", "coordinator", "contributor", "reviewer"] | None = None
    search: str = ""


class ActivityFeedArgs(BaseModel):
    space_id: str | None = Field(
        default=None,
        description="Optional project ID/name; defaults to active project (or recent user feed).",
    )
    member: str | None = Field(
        default=None,
        description="Optional member name, email, or user UUID to filter activity by actor.",
    )
    entity_type: str | None = Field(
        default=None,
        description="Optional filter: work_item, page, project, sticky, comment.",
    )
    from_date: str | None = Field(
        default=None,
        description="Optional inclusive start date (YYYY-MM-DD) for short-window standup checks.",
    )
    to_date: str | None = Field(
        default=None,
        description="Optional inclusive end date (YYYY-MM-DD).",
    )
    limit: int = Field(default=25, ge=1, le=60)


async def handle_list_projects(
    runtime: ProjectToolRuntime, args: ListProjectsArgs
) -> ProjectToolResult:
    projects = await runtime.gateway.projects.list_projects(
        project_type=args.project_type,
        search=args.search,
        priority=args.priority,
        is_archived=args.is_archived,
    )
    if (
        not args.search
        and not args.priority
        and args.is_archived is None
        and args.project_type == "all"
    ):
        runtime.projects = list(projects)
    return ProjectToolResult(
        tool="list_projects",
        status="ok",
        data={
            "total": len(projects),
            "projects": [p.model_dump(mode="json") for p in projects[:30]],
        },
    )


async def handle_get_project_overview(
    runtime: ProjectToolRuntime, args: ProjectRefArgs
) -> ProjectToolResult:
    space_id, err = await runtime.resolve_space_id(args.space_id)
    if err or not space_id:
        return ProjectToolResult(tool="get_project_overview", status="error", error=err)
    overview, milestones = await asyncio.gather(
        runtime.gateway.projects.get_project_overview(space_id),
        runtime.fetch_milestones_safe(space_id),
    )
    data = overview.model_dump(mode="json")
    data["milestones"] = milestones
    return ProjectToolResult(
        tool="get_project_overview",
        status="ok",
        data=data,
    )


async def handle_list_members(
    runtime: ProjectToolRuntime, args: ListMembersArgs
) -> ProjectToolResult:
    space_id, err = await runtime.resolve_space_id(args.space_id)
    if err or not space_id:
        return ProjectToolResult(tool="list_members", status="error", error=err)
    project_id, project_err = await runtime.resolve_project_id(space_id)
    if project_err or not project_id:
        return ProjectToolResult(tool="list_members", status="error", error=project_err)
    members = await runtime.gateway.projects.list_members(
        project_id,
        role=args.role,
        search=args.search,
        limit=100,
    )
    if not args.role and not args.search:
        runtime.members_by_space[space_id] = list(members)
    return ProjectToolResult(
        tool="list_members",
        status="ok",
        data={
            "space_id": space_id,
            "total": len(members),
            "members": [m.model_dump(mode="json") for m in members],
        },
    )


async def handle_list_labels(
    runtime: ProjectToolRuntime, args: ProjectRefArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="list_labels", status="error", error=err)
    labels = await runtime.get_labels(pid)
    return ProjectToolResult(
        tool="list_labels",
        status="ok",
        data={
            "space_id": pid,
            "total": len(labels),
            "labels": [lb.model_dump(mode="json") for lb in labels],
        },
    )


async def handle_get_project_activity(
    runtime: ProjectToolRuntime, args: ActivityFeedArgs
) -> ProjectToolResult:
    pid: str | None = runtime.scope.space_id
    if args.space_id or args.member:
        pid, err = await runtime.resolve_space_id(args.space_id)
        if err:
            return ProjectToolResult(tool="get_project_activity", status="error", error=err)

    actor_id: str | None = None
    if args.member and args.member.strip():
        raw_member = args.member.strip()
        if _UUID_RE.match(raw_member):
            actor_id = raw_member
        elif pid:
            actor_id, mem_err = await runtime.resolve_member_id(pid, raw_member)
            if mem_err:
                return ProjectToolResult(tool="get_project_activity", status="error", error=mem_err)

    entries, total_matching = await runtime.gateway.projects.list_activity(
        space_id=pid,
        actor_id=actor_id,
        entity_type=args.entity_type,
        from_date=args.from_date,
        to_date=args.to_date,
        limit=args.limit,
    )
    return ProjectToolResult(
        tool="get_project_activity",
        status="ok",
        data={
            "space_id": pid,
            "actor_id": actor_id,
            "total": total_matching,
            "returned": len(entries),
            "truncated": total_matching > len(entries),
            "items": [e.model_dump(mode="json") for e in entries],
        },
    )


def build_project_read_tools() -> tuple[ProjectToolSpec, ...]:
    """Build read-only Project, Member, Label, and Activity inspection commands."""
    return (
        ProjectToolSpec(
            name="list_projects",
            description="List all projects accessible to the user with IDs, roles, and priorities.",
            args_schema=ListProjectsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_projects,
        ),
        ProjectToolSpec(
            name="get_project_overview",
            description=(
                "Fetch high-level project dashboard metrics, lead, status updates, and recent activity."
            ),
            args_schema=ProjectRefArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_project_overview,
        ),
        ProjectToolSpec(
            name="list_members",
            description="List project team members with roles, user IDs, and emails.",
            args_schema=ListMembersArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_members,
        ),
        ProjectToolSpec(
            name="list_labels",
            description="List work-item labels defined in a project.",
            args_schema=ProjectRefArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_labels,
        ),
        ProjectToolSpec(
            name="get_project_activity",
            description=(
                "Fetch short-horizon recent activity events for a project (optionally filtered by "
                "`member`, `entity_type`, `from_date`, `to_date`)."
            ),
            args_schema=ActivityFeedArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_project_activity,
        ),
    )
