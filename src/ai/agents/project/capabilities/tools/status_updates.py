"""Project status update tools (`list_status_updates`, `create_status_update`)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.project.adapters.gateway.transport import encode_seg
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.shared.resilience.mutations import MutationRecord, record_turn_mutation


class ListStatusUpdatesArgs(BaseModel):
    space_id: str | None = Field(
        default=None, description="Target project ID (defaults to active project)."
    )


class CreateStatusUpdateArgs(BaseModel):
    status: Literal["on_track", "at_risk", "off_track"] = Field(
        ...,
        description="Project health status: 'on_track', 'at_risk', or 'off_track'.",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Concise summary of progress, blockers, or milestone notes.",
    )
    space_id: str | None = None


async def handle_list_status_updates(
    runtime: ProjectToolRuntime, args: ListStatusUpdatesArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="list_status_updates", status="error", error=err)
    updates = await runtime.gateway.planning.list_status_updates(pid)
    return ProjectToolResult(
        tool="list_status_updates",
        status="ok",
        data={"space_id": pid, "count": len(updates), "updates": updates},
    )


async def handle_create_status_update(
    runtime: ProjectToolRuntime, args: CreateStatusUpdateArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_space_id(args.space_id)
    if err or not pid:
        return ProjectToolResult(tool="create_status_update", status="error", error=err)
    created = await runtime.gateway.planning.create_status_update(
        pid, status=args.status, message=args.message
    )
    uid = str(created.get("id") or "").strip()
    if uid:
        record_turn_mutation(
            MutationRecord(
                tool="create_status_update",
                entity_type="status_update",
                entity_id=uid,
                label=f"{args.status}: {args.message[:60]}",
                undo_method="DELETE",
                undo_path=f"/api/v1/spaces/{encode_seg(pid)}/status-updates/{encode_seg(uid)}",
            )
        )
    return ProjectToolResult(tool="create_status_update", status="ok", data={"update": created})


def _confirm_create_status_update(args: dict[str, Any]) -> str:
    return f"Post `{args.get('status') or 'on_track'}` status update"


def build_status_update_tools() -> tuple[ProjectToolSpec, ...]:
    """Build project status update read and write commands."""
    return (
        ProjectToolSpec(
            name="list_status_updates",
            description="List chronological project status updates (on_track, at_risk, off_track).",
            args_schema=ListStatusUpdatesArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_status_updates,
        ),
        ProjectToolSpec(
            name="create_status_update",
            description="Post a new project status update summarizing progress and blockers.",
            args_schema=CreateStatusUpdateArgs,
            risk_tier="write",
            undo_policy="reversible",
            idempotent=False,
            handler=handle_create_status_update,
            describe_confirmation=_confirm_create_status_update,
        ),
    )
