"""Unit tests for Project milestones & server-side CPM enrichment (zero tool bloat)."""

from __future__ import annotations

import httpx
import pytest

from ai.agents.project.gateway.analytics_client import AnalyticsClient
from ai.agents.project.gateway.contracts import ProjectGatewayError
from ai.shared.gateway.transport import BackendTransport


@pytest.mark.asyncio
async def test_analytics_client_fetches_milestones_and_cpm() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/projects/proj-1/milestones":
            return httpx.Response(
                200,
                json={
                    "milestones": [
                        {
                            "id": "ms-1",
                            "title": "NeurIPS Submission",
                            "status": "in_progress",
                            "dueDate": "2026-05-15",
                            "progress": 60,
                            "totalWorkItems": 10,
                            "completedWorkItems": 6,
                        }
                    ]
                },
            )
        if request.url.path == "/api/v1/projects/proj-1/work-items/cpm":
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
        client = AnalyticsClient(transport)

        milestones = await client.list_milestones("proj-1")
        assert len(milestones) == 1
        assert milestones[0]["title"] == "NeurIPS Submission"
        assert milestones[0]["progress"] == 60

        cpm = await client.get_project_cpm("proj-1")
        assert cpm["critical_path"] == ["wi-1", "wi-3", "wi-7"]
        assert cpm["has_cycles"] is False
        assert len(cpm["violations"]) == 1
        assert cpm["project_duration_days"] == 14
