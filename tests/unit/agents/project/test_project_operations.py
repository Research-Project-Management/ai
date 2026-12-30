"""Regression unit tests for Project agent label clearing, workload audit, archive routes & dates."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ai.agents.project.adapters.gateway.contracts import ProjectScope, WorkItemSummary
from ai.agents.project.adapters.gateway.http import HttpProjectGateway
from ai.agents.project.adapters.gateway.work_items_client import _compute_is_overdue
from ai.agents.project.capabilities.tools.contracts import ProjectToolRuntime
from ai.agents.project.capabilities.tools.destructive_commands import UpdateProjectArgs
from ai.agents.project.capabilities.tools.work_items import (
    UpdateWorkItemArgs,
    handle_update_work_item,
)
from ai.agents.project.domain.analytics.health_audit import (
    HealthAuditContext,
    WorkloadImbalanceRule,
)


@pytest.mark.asyncio
async def test_update_work_item_empty_labels_sends_empty_label_ids() -> None:
    captured_body: dict[str, Any] = {}

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/proj-1/labels" and req.method == "GET":
            return httpx.Response(200, json={"labels": [{"id": "l1", "name": "Bug"}]})
        if req.url.path == "/api/v1/work-items/wi-1" and req.method == "PUT":
            captured_body.update(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200, json={"workItem": {"id": "wi-1", "title": "Task", "labels": []}}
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
            scope=ProjectScope(space_id="proj-1", space_type="project"),
        )
        res = await handle_update_work_item(
            runtime,
            UpdateWorkItemArgs(work_item_id="wi-1", labels=[]),
        )
    assert res.status == "ok"
    assert captured_body["labelIds"] == []


def test_workload_imbalance_rule_keys_by_assignee_id_and_multi_assignees() -> None:
    # Two distinct users sharing the display name "Minh" (3 items each) must NOT trigger imbalance
    same_name_items = tuple(
        WorkItemSummary(
            id=f"w-{i}",
            title=f"Item {i}",
            assignee_id="usr-1" if i < 3 else "usr-2",
            assignee_name="Minh",
        )
        for i in range(6)
    )
    rule = WorkloadImbalanceRule()
    assert (
        rule.evaluate(
            HealthAuditContext(space_id="p1", space_type="project", items=same_name_items)
        )
        == ()
    )

    # Multi-assignee items where usr-lead holds 5/6 active assignments
    concentrated = [
        WorkItemSummary(
            id=f"c-{i}",
            title=f"Item {i}",
            assignee_ids=("usr-lead",),
            assignee_names=("Lead Researcher",),
        )
        for i in range(5)
    ] + [
        WorkItemSummary(
            id="c-5",
            title="Item 5",
            assignee_ids=("usr-other",),
            assignee_names=("Collaborator",),
        )
    ]
    findings = rule.evaluate(
        HealthAuditContext(space_id="p1", space_type="project", items=tuple(concentrated))
    )
    assert len(findings) == 1
    assert "Lead Researcher" in findings[0].summary


@pytest.mark.asyncio
async def test_update_project_validator_archive_routes_and_date_only_due_date() -> None:
    with pytest.raises(ValidationError, match="at least one project field"):
        UpdateProjectArgs(space_id="proj-1")

    today_utc = datetime.now(UTC).strftime("%Y-%m-%d")
    assert _compute_is_overdue(today_utc, completed=False, explicit=None) is False
    assert _compute_is_overdue("2020-01-01", completed=False, explicit=None) is True

    seen: list[tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8")) if req.content else None
        seen.append((req.method, req.url.path, body))
        if req.url.path == "/api/v1/projects/p1/archive" and req.method == "PATCH":
            return httpx.Response(
                200, json={"project": {"id": "p1", "name": "P1", "isArchived": True}}
            )
        if req.url.path == "/api/v1/projects/p1/unarchive" and req.method == "PATCH":
            return httpx.Response(
                200, json={"project": {"id": "p1", "name": "P1", "isArchived": False}}
            )
        if req.url.path == "/api/v1/projects/p1" and req.method == "PUT":
            return httpx.Response(
                200,
                json={
                    "project": {
                        "id": "p1",
                        "name": (body or {}).get("name", "P1"),
                        "isArchived": False,
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpProjectGateway(
            base_url="http://backend.local",
            http_client=client,
            token_provider=lambda: "proj-jwt",
        )
        archived = await gw.projects.update_project("p1", is_archived=True)
        assert archived.is_archived is True

        unarchived_renamed = await gw.projects.update_project(
            "p1", name="Restored P1", is_archived=False
        )
        assert unarchived_renamed.name == "Restored P1"

    assert seen == [
        ("PATCH", "/api/v1/projects/p1/archive", None),
        ("PATCH", "/api/v1/projects/p1/unarchive", None),
        ("PUT", "/api/v1/projects/p1", {"name": "Restored P1"}),
    ]
