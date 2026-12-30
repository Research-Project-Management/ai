"""Unit tests for canonical Planning/CPM/Health rules, Weekly Report, and Widgets."""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from ai.agents.project.adapters.gateway.analytics_client import AnalyticsClient
from ai.agents.project.adapters.gateway.contracts import (
    ProjectAnalytics,
    ProjectGatewayError,
    ProjectScope,
    WorkItemSummary,
)
from ai.agents.project.adapters.gateway.http import HttpProjectGateway
from ai.agents.project.adapters.gateway.planning_client import PlanningClient
from ai.agents.project.capabilities.tools.analytics_commands import (
    WeeklyReportArgs,
    handle_audit_project_health,
    handle_get_overdue_report,
    handle_get_weekly_report,
    handle_get_workload_distribution,
)
from ai.agents.project.capabilities.tools.contracts import ProjectToolRuntime
from ai.agents.project.capabilities.tools.project_reads import ProjectRefArgs
from ai.agents.project.capabilities.tools.work_item_reads import (
    GetMyWorkItemsArgs,
    ListWorkItemsArgs,
    handle_get_my_work_items,
    handle_list_work_items,
)
from ai.agents.project.domain.analytics.health_audit import audit_project_health
from ai.shared.gateway.transport import BackendTransport


@pytest.mark.asyncio
async def test_planning_and_analytics_clients_fetch_canonical_milestones_and_cpm() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/spaces/proj-1/milestones":
            return httpx.Response(
                200,
                json={
                    "milestones": [
                        {
                            "id": "ms-1",
                            "name": "NeurIPS Submission",
                            "status": "active",
                            "targetDate": "2026-05-15",
                            "progress": {
                                "totalItems": 10,
                                "completedItems": 6,
                                "percentage": 60,
                            },
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/spaces/proj-1/work-items/cpm":
            return httpx.Response(
                200,
                json={
                    "criticalPath": ["wi-1", "wi-3", "wi-7"],
                    "hasCycles": False,
                    "cycles": [],
                    "violations": [{"workItemId": "wi-3", "reason": "starts_before_blocker"}],
                    "projectDurationDays": 14,
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        transport = BackendTransport(
            base_url="http://backend.local",
            service="Project",
            error_factory=ProjectGatewayError,
            http_client=http,
            token_provider=lambda: "jwt",
        )
        planning = PlanningClient(transport)
        analytics = AnalyticsClient(transport)

        milestones = await planning.list_milestones("proj-1")
        assert len(milestones) == 1
        assert milestones[0]["title"] == "NeurIPS Submission"
        assert milestones[0]["progress"] == 60
        assert milestones[0]["total_items"] == 10
        assert milestones[0]["completed_items"] == 6

        cpm = await analytics.get_project_cpm("proj-1")
        assert cpm["critical_path"] == ["wi-1", "wi-3", "wi-7"]
        assert cpm["has_cycles"] is False
        assert len(cpm["violations"]) == 1
        assert cpm["project_duration_days"] == 14


def test_health_audit_evaluates_cpm_cycles_violations_overdue_milestones_and_analytics_max() -> (
    None
):
    report = audit_project_health(
        items=[WorkItemSummary(id="wi-1", title="Active task", completed=False, is_overdue=False)],
        analytics=ProjectAnalytics(space_id="proj-1", total_items=12, overdue_items=4),
        space_id="proj-1",
            space_type="project",
        cpm={
            "has_cycles": True,
            "cycles": [["wi-1", "wi-2"]],
            "violations": [{"workItemId": "wi-3", "reason": "starts_before_blocker"}],
        },
        milestones=[
            {
                "id": "ms-late",
                "name": "ICML Deadline",
                "status": "active",
                "due_date": "2020-01-01",
            },
            {
                "id": "ms-done",
                "name": "Done Milestone",
                "status": "completed",
                "due_date": "2020-01-01",
            },
        ],
    )
    categories = {f.category: f for f in report.findings}
    assert categories["dependency_cycle"].severity == "high"
    assert "wi-1" in categories["dependency_cycle"].affected_ids
    assert categories["schedule_violation"].severity == "medium"
    assert "wi-3" in categories["schedule_violation"].affected_ids
    assert categories["overdue_milestone"].affected_ids == ("ms-late",)
    assert report.overdue_count == 4


@pytest.mark.asyncio
async def test_weekly_report_hits_canonical_space_route() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/p-lab/analytics/report" and req.method == "GET":
            return httpx.Response(
                200,
                json={"rangeDays": 14, "markdown": "## Lab Progress\n- Completed 6 items"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        gw = HttpProjectGateway(
            base_url="http://backend.local",
            http_client=http,
            token_provider=lambda: "jwt",
        )
        runtime = ProjectToolRuntime(
            gateway=gw,
            scope=ProjectScope(space_id="p-lab", space_type="project", user_id="u-1"),
        )
        weekly = await handle_get_weekly_report(runtime, WeeklyReportArgs(days=14))
        assert weekly.status == "ok"
        assert "Lab Progress" in weekly.data["markdown"]


@pytest.mark.asyncio
async def test_work_item_lists_stay_under_7000_chars_at_limit_100_and_attach_widgets() -> None:
    hundred_items = [
        {
            "id": str(uuid.uuid4()),
            "identifier": f"FLUX-{i}",
            "title": f"Implement deep benchmark pipeline stage {i} with long verification notes",
            "description": "X" * 900,
            "state": {"name": "In Progress", "group": "started"},
            "priority": "urgent" if i % 4 == 0 else "high",
            "assignee": {"id": str(uuid.uuid4()), "name": "Nguyen Minh Anh"},
            "assignees": [{"id": str(uuid.uuid4()), "name": "Nguyen Minh Anh"}],
            "labels": [{"id": str(uuid.uuid4()), "name": "Benchmark"}],
            "dueDate": "2020-05-01T00:00:00Z",
            "completed": False,
        }
        for i in range(100)
    ]

    your_work_params: list[dict[str, str]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/p-100/work-items":
            return httpx.Response(200, json={"workItems": hundred_items, "total": 125})
        if req.url.path == "/api/v1/analytics/your-work":
            your_work_params.append(dict(req.url.params))
            return httpx.Response(200, json={"assigned": hundred_items})
        if req.url.path == "/api/v1/spaces/p-100/work-items/analytics":
            return httpx.Response(
                200,
                json={
                    "totalItems": 125,
                    "completedItems": 25,
                    "overdueItems": 100,
                    "completionRate": 0.2,
                },
            )
        if req.url.path == "/api/v1/spaces/p-100/milestones":
            return httpx.Response(200, json={"milestones": []})
        if req.url.path == "/api/v1/spaces/p-100/work-items/cpm":
            return httpx.Response(200, json={})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        gw = HttpProjectGateway(
            base_url="http://backend.local",
            http_client=http,
            token_provider=lambda: "jwt",
        )
        runtime = ProjectToolRuntime(
            gateway=gw,
            scope=ProjectScope(space_id="p-100", space_type="project", user_id="u-1"),
        )

        res_list = await handle_list_work_items(runtime, ListWorkItemsArgs(limit=100))
        serialized_list = json.dumps(res_list.data, ensure_ascii=False)
        assert len(serialized_list) < 7_000
        assert res_list.data["returned"] == 100
        assert res_list.data["truncated"] is True
        assert res_list.data["state_priority_matrix"] == {"started": {"urgent": 25, "high": 75}}
        assert "X" * 50 not in serialized_list

        res_my = await handle_get_my_work_items(
            runtime, GetMyWorkItemsArgs(space_id="p-100", limit=100)
        )
        assert len(json.dumps(res_my.data, ensure_ascii=False)) < 7_000
        assert your_work_params == [{"spaceId": "p-100"}]

        await gw.work_items.get_my_work_items()
        assert your_work_params[-1] == {}

        await handle_get_overdue_report(runtime, ProjectRefArgs())
        await handle_get_workload_distribution(runtime, ProjectRefArgs())
        await handle_audit_project_health(runtime, ProjectRefArgs())

        titles = {(w["type"], w["title"]) for w in runtime.widgets}
        assert ("work_item_overview", "Work Items Overview") in titles
        assert ("work_item_overview", "My Work Items") in titles
        assert ("work_item_overview", "Overdue Work Items") in titles
        assert ("metric_summary", "Workload & Project Metrics") in titles
        assert ("metric_summary", "Project Health Summary") in titles
