"""Sub-client handling milestones, status updates, work-item relations, states, and history."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ai.agents.project.adapters.gateway.transport import encode_seg
from ai.shared.gateway.transport import BackendTransport


def _unwrap_list(raw: Any, *keys: str) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in (*keys, "items", "data", "results"):
            val = raw.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
    return []


def _normalize_milestone(entry: dict[str, Any]) -> dict[str, Any]:
    prog = entry.get("progress")
    prog_dict = prog if isinstance(prog, dict) else {}
    name = str(entry.get("name") or entry.get("title") or "").strip()
    due = (
        entry.get("targetDate")
        or entry.get("dueDate")
        or entry.get("due_date")
        or entry.get("target_date")
    )
    total_items = (
        prog_dict.get("totalItems")
        if prog_dict.get("totalItems") is not None
        else (entry.get("totalWorkItems") or entry.get("totalItems"))
    )
    completed_items = (
        prog_dict.get("completedItems")
        if prog_dict.get("completedItems") is not None
        else (entry.get("completedWorkItems") or entry.get("completedItems"))
    )
    pct = prog_dict.get("percentage") if prog_dict else prog
    return {
        "id": str(entry.get("id") or ""),
        "name": name,
        "title": name,
        "description": str(entry.get("description") or "").strip(),
        "status": str(entry.get("status") or "").strip().lower(),
        "due_date": str(due) if due else None,
        "target_date": str(due) if due else None,
        "progress": pct,
        "total_items": total_items,
        "completed_items": completed_items,
    }


class PlanningClient:
    """Adapter for milestones, status updates, work-item relations, states, and item history."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_milestones(
        self,
        project_id: str,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        pid = encode_seg(project_id)
        params = {"status": status.strip()} if status and status.strip() else None
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{pid}/milestones",
            params=params,
        )
        entries = _unwrap_list(raw, "milestones")
        return [_normalize_milestone(entry) for entry in entries[:35]]

    async def create_milestone(
        self,
        project_id: str,
        *,
        name: str,
        description: str | None = None,
        target_date: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        body: dict[str, Any] = {"name": name.strip()}
        if description is not None and description.strip():
            body["description"] = description.strip()
        if target_date is not None and target_date.strip():
            body["targetDate"] = target_date.strip()
        if status is not None and status.strip():
            body["status"] = status.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/milestones",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def update_milestone(
        self,
        project_id: str,
        milestone_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        target_date: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        mid = encode_seg(milestone_id)
        body: dict[str, Any] = {}
        if name is not None and name.strip():
            body["name"] = name.strip()
        if description is not None:
            body["description"] = description.strip()
        if target_date is not None:
            body["targetDate"] = target_date.strip() or None
        if status is not None and status.strip():
            body["status"] = status.strip()
        raw = await self._transport.request(
            "PATCH",
            f"/api/v1/spaces/{pid}/milestones/{mid}",
            json_body=body,
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def link_milestone_work_items(
        self,
        project_id: str,
        milestone_id: str,
        *,
        work_item_ids: Sequence[str],
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        mid = encode_seg(milestone_id)
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/milestones/{mid}/work-items",
            json_body={"workItemIds": [wid.strip() for wid in work_item_ids if wid.strip()]},
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def list_status_updates(self, project_id: str) -> list[dict[str, Any]]:
        pid = encode_seg(project_id)
        raw = await self._transport.request("GET", f"/api/v1/spaces/{pid}/status-updates")
        return _unwrap_list(raw, "updates")

    async def create_status_update(
        self,
        project_id: str,
        *,
        status: Literal["on_track", "at_risk", "off_track"],
        message: str,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/status-updates",
            json_body={"status": status, "message": message.strip()},
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def list_work_item_relations(self, work_item_id: str) -> list[dict[str, Any]]:
        wid = encode_seg(work_item_id)
        raw = await self._transport.request("GET", f"/api/v1/work-items/{wid}/relations")
        return _unwrap_list(raw, "relations")

    async def add_work_item_relation(
        self,
        work_item_id: str,
        *,
        target_work_item_id: str,
        relation_type: str,
    ) -> dict[str, Any]:
        wid = encode_seg(work_item_id)
        raw = await self._transport.request(
            "POST",
            f"/api/v1/work-items/{wid}/relations",
            json_body={
                "targetWorkItemId": target_work_item_id.strip(),
                "type": relation_type.strip(),
            },
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def remove_work_item_relation(
        self,
        work_item_id: str,
        target_work_item_id: str,
    ) -> dict[str, Any]:
        wid = encode_seg(work_item_id)
        tid = encode_seg(target_work_item_id)
        raw = await self._transport.request(
            "DELETE",
            f"/api/v1/work-items/{wid}/relations/{tid}",
        )
        return raw if isinstance(raw, dict) else {"result": raw}

    async def list_project_states(self, project_id: str) -> list[dict[str, Any]]:
        pid = encode_seg(project_id)
        raw = await self._transport.request("GET", f"/api/v1/projects/{pid}/settings/states")
        return _unwrap_list(raw, "states")

    async def get_work_item_history(
        self,
        work_item_id: str,
        *,
        sort: Literal["asc", "desc"] = "desc",
    ) -> list[dict[str, Any]]:
        wid = encode_seg(work_item_id)
        raw = await self._transport.request(
            "GET",
            f"/api/v1/work-items/{wid}/activity",
            params={"sort": sort},
        )
        return _unwrap_list(raw, "activities", "history")
