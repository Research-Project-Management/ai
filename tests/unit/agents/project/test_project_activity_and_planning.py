"""Unit tests for 3-tier project activity, work-item history, temporal filters, and planning tools."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from ai.agents.project.adapters.gateway.contracts import ProjectMember, ProjectScope
from ai.agents.project.adapters.gateway.http import HttpProjectGateway
from ai.agents.project.capabilities.tools.contracts import ProjectToolRuntime
from ai.agents.project.capabilities.tools.milestones import (
    CreateMilestoneArgs,
    LinkMilestoneWorkItemsArgs,
    ListMilestonesArgs,
    UpdateMilestoneArgs,
    handle_create_milestone,
    handle_link_milestone_work_items,
    handle_list_milestones,
    handle_update_milestone,
)
from ai.agents.project.capabilities.tools.project_reads import (
    ActivityFeedArgs,
    handle_get_project_activity,
)
from ai.agents.project.capabilities.tools.registry import build_default_project_tool_registry
from ai.agents.project.capabilities.tools.relations import (
    AddWorkItemRelationArgs,
    ListProjectStatesArgs,
    ListWorkItemRelationsArgs,
    RemoveWorkItemRelationArgs,
    handle_add_work_item_relation,
    handle_list_project_states,
    handle_list_work_item_relations,
    handle_remove_work_item_relation,
)
from ai.agents.project.capabilities.tools.status_updates import (
    CreateStatusUpdateArgs,
    ListStatusUpdatesArgs,
    handle_create_status_update,
    handle_list_status_updates,
)
from ai.agents.project.capabilities.tools.work_item_reads import (
    GetWorkItemArgs,
    ListWorkItemsArgs,
    handle_get_work_item,
    handle_list_work_items,
)
from ai.shared.resilience.mutations import MemoryJournal, bind_turn_journal


def _build_runtime(
    handler: Any,
    *,
    project_id: str = "550e8400-e29b-41d4-a716-446655440000",
    members: list[ProjectMember] | None = None,
) -> ProjectToolRuntime:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gateway = HttpProjectGateway(
        base_url="http://backend.test",
        http_client=client,
        token_provider=lambda: "tok",
        internal_api_key="internal-key",
    )
    runtime = ProjectToolRuntime(
        gateway=gateway,
        scope=ProjectScope(project_id=project_id, space_id=project_id, user_id="u-lead"),
    )
    if members is not None:
        runtime.members_by_project[project_id] = members
    return runtime


def test_registry_exposes_get_project_activity_and_planning_tools() -> None:
    registry = build_default_project_tool_registry()
    names = {tool_spec.name for tool_spec in registry.specs}
    assert "get_project_activity" in names
    assert "get_workspace_activity" not in names
    assert {
        "list_milestones",
        "create_milestone",
        "update_milestone",
        "link_milestone_work_items",
        "list_status_updates",
        "create_status_update",
        "list_work_item_relations",
        "add_work_item_relation",
        "remove_work_item_relation",
        "list_project_states",
        "get_weekly_report",
    }.issubset(names)


@pytest.mark.asyncio
async def test_get_project_activity_rejects_ambiguous_member_name() -> None:
    called = False

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"items": [], "total": 0})

    runtime = _build_runtime(
        _handler,
        members=[
            ProjectMember(user_id="u1", name="Nguyen Minh Anh", email="minhanh@lab.edu"),
            ProjectMember(user_id="u2", name="Nguyen Minh Quan", email="minhquan@lab.edu"),
        ],
    )
    res = await handle_get_project_activity(runtime, ActivityFeedArgs(member="Minh"))
    assert res.status == "error"
    assert res.error is not None
    assert "Nguyen Minh Anh" in res.error and "Nguyen Minh Quan" in res.error
    assert called is False


@pytest.mark.asyncio
async def test_get_project_activity_supports_former_member_uuid_date_range_and_truncation() -> None:
    captured_params: dict[str, str] = {}
    captured_path = ""
    former_uuid = "550e8400-e29b-41d4-a716-446655440099"

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal captured_path
        captured_path = req.url.path
        captured_params.update(dict(req.url.params))
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "act-1",
                        "entityType": "work_item",
                        "entityId": "wi-1",
                        "verb": "completed",
                        "actor": {"name": "Former Intern"},
                        "createdAt": "2025-02-10T09:00:00Z",
                    },
                    {
                        "id": "act-2",
                        "entityType": "work_item",
                        "entityId": "wi-2",
                        "verb": "updated",
                        "actor": {"name": "Former Intern"},
                        "createdAt": "2025-02-09T09:00:00Z",
                    },
                ],
                "total": 1061,
            },
        )

    # Former member is NOT in current `members` list, yet UUID pass-through succeeds
    runtime = _build_runtime(
        _handler,
        members=[ProjectMember(user_id="u1", name="Active Lead", email="lead@lab.edu")],
    )
    res = await handle_get_project_activity(
        runtime,
        ActivityFeedArgs(
            member=former_uuid,
            from_date="2025-01-01",
            to_date="2025-03-31",
            limit=2,
        ),
    )
    assert res.status == "ok"
    assert captured_path.endswith("/activities") and "/api/v1/spaces/" in captured_path
    assert captured_params["actorId"] == former_uuid
    assert captured_params["from"] == "2025-01-01"
    assert captured_params["to"] == "2025-03-31"
    assert res.data["total"] == 1061
    assert res.data["returned"] == 2
    assert res.data["truncated"] is True


@pytest.mark.asyncio
async def test_list_work_items_temporal_range_and_truncation_metadata() -> None:
    captured_params: dict[str, str] = {}
    captured_path = ""

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal captured_path
        captured_path = req.url.path
        captured_params.update(dict(req.url.params))
        return httpx.Response(
            200,
            json={
                "workItems": [
                    {
                        "id": "wi-1",
                        "identifier": "FLUX-1",
                        "title": "Paper draft",
                        "completed": True,
                    }
                ],
                "total": 48,
            },
        )

    runtime = _build_runtime(
        _handler,
        members=[ProjectMember(user_id="u-ha", name="Le Thu Ha", email="ha@lab.edu")],
    )
    res = await handle_list_work_items(
        runtime,
        ListWorkItemsArgs(
            assignee="Le Thu Ha",
            completed=True,
            updated_at="2025-01-01..2025-12-31",
            limit=1,
        ),
    )
    assert res.status == "ok"
    assert captured_path.endswith("/work-items") and "/api/v1/spaces/" in captured_path
    assert captured_params["assigneeId"] == "u-ha"
    assert captured_params["updatedAt"] == "2025-01-01..2025-12-31"
    assert res.data["total"] == 48
    assert res.data["returned"] == 1
    assert res.data["truncated"] is True


@pytest.mark.asyncio
async def test_get_work_item_with_include_history_fetches_audit_trail() -> None:
    seen_paths: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path.endswith("/comments"):
            return httpx.Response(200, json=[{"id": "c1", "content": "LGTM"}])
        if req.url.path.endswith("/activity"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "h1",
                        "verb": "updated",
                        "field": "dueDate",
                        "oldValue": "2026-10-01",
                        "newValue": "2026-10-15",
                    }
                ],
            )
        return httpx.Response(
            200,
            json={"id": "wi-42", "identifier": "FLUX-42", "title": "Benchmark GPU"},
        )

    runtime = _build_runtime(_handler)
    res = await handle_get_work_item(
        runtime,
        GetWorkItemArgs(work_item_id="FLUX-42", include_comments=True, include_history=True),
    )
    assert res.status == "ok"
    assert "/api/v1/work-items/wi-42/activity" in seen_paths
    assert len(res.data["history"]) == 1
    assert res.data["history"][0]["field"] == "dueDate"
    assert res.data["history_truncated"] is False


@pytest.mark.asyncio
async def test_milestones_status_updates_relations_and_undo_records() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/milestones"):
            return httpx.Response(201, json={"id": "ms-1", "name": "Camera Ready"})
        if req.method == "GET" and req.url.path.endswith("/milestones"):
            return httpx.Response(200, json=[{"id": "ms-1", "name": "Camera Ready"}])
        if req.method == "PATCH" and "/milestones/ms-1" in req.url.path:
            return httpx.Response(200, json={"id": "ms-1", "status": "completed"})
        if req.method == "POST" and req.url.path.endswith("/milestones/ms-1/work-items"):
            return httpx.Response(200, json={"linked": 2})
        if (
            req.method == "POST"
            and req.url.path == "/api/v1/spaces/550e8400-e29b-41d4-a716-446655440000/status-updates"
        ):
            return httpx.Response(201, json={"id": "up-1", "status": "on_track"})
        if (
            req.method == "GET"
            and req.url.path == "/api/v1/spaces/550e8400-e29b-41d4-a716-446655440000/status-updates"
        ):
            return httpx.Response(200, json=[{"id": "up-1", "status": "on_track"}])
        if req.url.path.endswith("/relations") and req.method == "POST":
            return httpx.Response(201, json={"message": "Relation added"})
        if req.url.path.endswith("/relations") and req.method == "GET":
            return httpx.Response(200, json=[{"type": "blocks", "targetWorkItemId": "wi-2"}])
        if "/relations/wi-2" in req.url.path and req.method == "DELETE":
            return httpx.Response(200, json={"message": "Relation removed"})
        if req.url.path.endswith("/settings/states"):
            return httpx.Response(200, json=[{"id": "st-1", "name": "Peer Review", "sequence": 2}])
        return httpx.Response(404, json={"detail": "unexpected route"})

    runtime = _build_runtime(_handler)
    journal = MemoryJournal()
    with bind_turn_journal(journal, space_id="sp-1", trace_id="tr-1"):
        ms_create = await handle_create_milestone(
            runtime, CreateMilestoneArgs(name="Camera Ready", target_date="2026-12-20")
        )
        assert ms_create.status == "ok"

        su_create = await handle_create_status_update(
            runtime,
            CreateStatusUpdateArgs(status="on_track", message="Experiments reproducible."),
        )
        assert su_create.status == "ok"
    records = journal.list_mutations("sp-1", "tr-1")
    assert {m.tool for m in records} == {"create_milestone", "create_status_update"}
    status_mut = next(m for m in records if m.tool == "create_status_update")
    assert (
        status_mut.undo_path
        == "/api/v1/spaces/550e8400-e29b-41d4-a716-446655440000/status-updates/up-1"
    )

    assert (await handle_list_milestones(runtime, ListMilestonesArgs())).data["count"] == 1
    assert (
        await handle_update_milestone(
            runtime, UpdateMilestoneArgs(milestone_id="ms-1", status="completed")
        )
    ).status == "ok"
    assert (
        await handle_link_milestone_work_items(
            runtime,
            LinkMilestoneWorkItemsArgs(milestone_id="ms-1", work_item_ids=["wi-1", "wi-2"]),
        )
    ).status == "ok"
    assert (await handle_list_status_updates(runtime, ListStatusUpdatesArgs())).data["count"] == 1
    assert (
        await handle_add_work_item_relation(
            runtime,
            AddWorkItemRelationArgs(
                work_item_id="wi-1", target_work_item_id="wi-2", relation_type="blocks"
            ),
        )
    ).status == "ok"
    assert (
        await handle_list_work_item_relations(
            runtime, ListWorkItemRelationsArgs(work_item_id="wi-1")
        )
    ).data["count"] == 1
    assert (
        await handle_remove_work_item_relation(
            runtime,
            RemoveWorkItemRelationArgs(work_item_id="wi-1", target_work_item_id="wi-2"),
        )
    ).status == "ok"
    assert (await handle_list_project_states(runtime, ListProjectStatesArgs())).data["count"] == 1
