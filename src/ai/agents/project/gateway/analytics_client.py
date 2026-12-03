"""Sub-client handling project analytics endpoints."""

from __future__ import annotations

from typing import Any

from ai.agents.project.gateway.contracts import (
    ProjectAnalytics,
    ProjectGatewayError,
)
from ai.shared.gateway.transport import BackendTransport, encode_seg


class AnalyticsClient:
    """Adapter for `/api/v1/projects/:id/analytics`."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def get_project_analytics(self, project_id: str) -> ProjectAnalytics:
        raw = await self._transport.request(
            "GET",
            f"/api/v1/projects/{encode_seg(project_id)}/work-items/analytics",
        )
        if not isinstance(raw, dict):
            raise ProjectGatewayError(502, "Unexpected analytics payload format from Backend")

        state_groups_raw = raw.get("stateGroups") or raw.get("byStateGroup")
        priority_raw = raw.get("priority") or raw.get("byPriority")
        state_groups = (
            {str(k): int(v) for k, v in state_groups_raw.items() if isinstance(v, int | float)}
            if isinstance(state_groups_raw, dict)
            else {}
        )
        total_raw = raw.get("totalItems") if raw.get("totalItems") is not None else raw.get("total")
        completed_raw = (
            raw.get("completedItems")
            if raw.get("completedItems") is not None
            else raw.get("completed")
        )
        in_progress_raw = (
            raw.get("inProgressItems")
            if raw.get("inProgressItems") is not None
            else state_groups.get("started")
        )
        overdue_raw = (
            raw.get("overdueItems") if raw.get("overdueItems") is not None else raw.get("overdue")
        )
        return ProjectAnalytics(
            project_id=project_id,
            total_items=int(total_raw or 0),
            completed_items=int(completed_raw or 0),
            in_progress_items=int(in_progress_raw or 0),
            overdue_items=int(overdue_raw or 0),
            unassigned_items=int(raw.get("unassignedItems") or 0),
            completion_rate=float(raw.get("completionRate") or 0.0),
            state_groups=state_groups,
            states=(
                [s for s in raw["states"] if isinstance(s, dict)]
                if isinstance(raw.get("states"), list)
                else []
            ),
            priority=(
                {str(k): int(v) for k, v in priority_raw.items() if isinstance(v, int | float)}
                if isinstance(priority_raw, dict)
                else {}
            ),
            assignee=(
                [a for a in raw["assignee"] if isinstance(a, dict)]
                if isinstance(raw.get("assignee"), list)
                else []
            ),
            labels=(
                [lb for lb in raw["labels"] if isinstance(lb, dict)]
                if isinstance(raw.get("labels"), list)
                else []
            ),
        )

    async def list_milestones(self, project_id: str) -> list[dict[str, Any]]:
        """Fetch project milestones with completion progress."""
        raw = await self._transport.request(
            "GET",
            f"/api/v1/projects/{encode_seg(project_id)}/milestones",
        )
        items = (
            raw.get("milestones") or raw.get("items") or raw.get("data") or []
            if isinstance(raw, dict)
            else raw
        )
        if not isinstance(items, list):
            return []
        result: list[dict[str, Any]] = []
        for entry in items[:25]:
            if not isinstance(entry, dict):
                continue
            result.append(
                {
                    "id": str(entry.get("id") or ""),
                    "title": str(entry.get("title") or entry.get("name") or "").strip(),
                    "status": str(entry.get("status") or ""),
                    "due_date": entry.get("dueDate") or entry.get("targetDate"),
                    "progress": entry.get("progress"),
                    "total_items": entry.get("totalWorkItems") or entry.get("totalItems"),
                    "completed_items": entry.get("completedWorkItems")
                    or entry.get("completedItems"),
                }
            )
        return result

    async def get_project_cpm(self, project_id: str) -> dict[str, Any]:
        """Fetch server-side Critical Path Method (CPM), dependency cycles, and schedule violations."""
        raw = await self._transport.request(
            "GET",
            f"/api/v1/projects/{encode_seg(project_id)}/work-items/cpm",
        )
        if not isinstance(raw, dict):
            return {}
        critical_path = raw.get("criticalPath") or raw.get("critical_path") or []
        cycles = raw.get("cycles") or []
        violations = raw.get("violations") or raw.get("scheduleViolations") or []
        return {
            "critical_path": critical_path[:25] if isinstance(critical_path, list) else [],
            "has_cycles": bool(raw.get("hasCycles") or cycles),
            "cycles": cycles[:10] if isinstance(cycles, list) else [],
            "violations": violations[:20] if isinstance(violations, list) else [],
            "project_duration_days": raw.get("projectDurationDays")
            or raw.get("projectDuration"),
        }
