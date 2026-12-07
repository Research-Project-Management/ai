"""Unit tests for canonical Planning/CPM/Health rules, Experiments tools, Widgets & Spill safety."""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest

from ai.agents.project.analytics.health_audit import audit_project_health
from ai.agents.project.gateway.analytics_client import AnalyticsClient
from ai.agents.project.gateway.contracts import (
    ProjectAnalytics,
    ProjectGatewayError,
    ProjectScope,
    WorkItemSummary,
)
from ai.agents.project.gateway.http import HttpProjectGateway
from ai.agents.project.gateway.planning_client import PlanningClient
from ai.agents.project.tools.analytics_commands import (
    WeeklyReportArgs,
    handle_audit_project_health,
    handle_get_overdue_report,
    handle_get_weekly_report,
    handle_get_workload_distribution,
)
from ai.agents.project.tools.contracts import ProjectToolRuntime
from ai.agents.project.tools.experiments import (
    CheckManuscriptDriftArgs,
    CompareExperimentRunsArgs,
    ListExperimentArtifactsArgs,
    ListExperimentsArgs,
    ProposeExperimentProtocolArgs,
    ProposeExperimentSweepArgs,
    ProtocolStepInput,
    SyncExperimentTableToPageArgs,
    build_experiment_tools,
    handle_check_manuscript_drift,
    handle_compare_experiment_runs,
    handle_list_experiment_artifacts,
    handle_list_experiments,
    handle_propose_experiment_protocol,
    handle_propose_experiment_sweep,
    handle_sync_experiment_table_to_page,
)
from ai.agents.project.tools.project_reads import ProjectRefArgs
from ai.agents.project.tools.work_item_reads import (
    GetMyWorkItemsArgs,
    ListWorkItemsArgs,
    handle_get_my_work_items,
    handle_list_work_items,
)
from ai.orchestrator.context_sections import render_experiments_context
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


def test_health_audit_evaluates_cpm_cycles_violations_overdue_milestones_and_analytics_max() -> None:
    report = audit_project_health(
        items=[WorkItemSummary(id="wi-1", title="Active task", completed=False, is_overdue=False)],
        analytics=ProjectAnalytics(project_id="proj-1", total_items=12, overdue_items=4),
        project_id="proj-1",
        cpm={
            "has_cycles": True,
            "cycles": [["wi-1", "wi-2"]],
            "violations": [{"workItemId": "wi-3", "reason": "starts_before_blocker"}],
        },
        milestones=[
            {"id": "ms-late", "name": "ICML Deadline", "status": "active", "due_date": "2020-01-01"},
            {"id": "ms-done", "name": "Done Milestone", "status": "completed", "due_date": "2020-01-01"},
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
async def test_experiments_tools_and_weekly_report_hit_canonical_space_routes() -> None:
    seen: list[tuple[str, str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8")) if req.content else None
        seen.append((req.method, req.url.path, body))
        if req.url.path == "/api/v1/spaces/p-exp/experiments" and req.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "exp-1",
                        "code": "EXP-01",
                        "name": "Transformer Ablation",
                        "domain": "ai-ml",
                        "hypothesis": "Rotary embeddings improve perplexity",
                        "_count": {"runs": 3},
                    }
                ],
            )
        if req.url.path == "/api/v1/spaces/p-exp/experiment-runs" and req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "run-1",
                            "experimentId": "exp-1",
                            "name": "baseline-seed-1",
                            "status": "completed",
                            "isBaseline": True,
                            "hyperparameters": {"lr": 1e-4, "seed": 1},
                            "summaryMetrics": {"f1": 0.88, "loss": 0.31},
                        },
                        {
                            "id": "run-2",
                            "experimentId": "exp-1",
                            "name": "rope-seed-1",
                            "status": "completed",
                            "isSota": True,
                            "hyperparameters": {"lr": 1e-4, "rope": True, "seed": 1},
                            "summaryMetrics": {"f1": 0.92, "loss": 0.24},
                        },
                    ],
                    "total": 2,
                },
            )
        if req.url.path == "/api/v1/spaces/p-exp/experiment-runs/compare" and req.method == "POST":
            return httpx.Response(
                200,
                json={
                    "baselineRunId": "run-1",
                    "metricKeys": ["f1", "loss"],
                    "paretoOptimalRunIds": ["run-2"],
                    "rows": [
                        {"runId": "run-1", "ablationFactor": "baseline", "isParetoOptimal": False},
                        {"runId": "run-2", "ablationFactor": "rope", "isParetoOptimal": True},
                    ],
                },
            )
        if (
            req.url.path == "/api/v1/spaces/p-exp/experiment-governance/sweeps/sw-1/analysis"
            and req.method == "GET"
        ):
            return httpx.Response(
                200,
                json={
                    "sweep": {"id": "sw-1", "runs": [{"id": "run-1"}, {"id": "run-2"}]},
                    "bestRunId": "run-2",
                    "bestValue": 0.92,
                    "trialCount": 2,
                },
            )
        if req.url.path == "/api/v1/spaces/p-exp/analytics/report" and req.method == "GET":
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
            scope=ProjectScope(project_id="p-exp", space_id="p-exp", user_id="u-1"),
        )

        listed = await handle_list_experiments(runtime, ListExperimentsArgs(run_limit=10))
        assert listed.status == "ok"
        assert listed.data["experiment_count"] == 1
        assert listed.data["total_runs"] == 2

        compared = await handle_compare_experiment_runs(
            runtime,
            CompareExperimentRunsArgs(
                sweep_id="sw-1",
                metric_directions={"loss": "minimize", "f1": "maximize"},
                objective_keys=["f1", "loss"],
            ),
        )
        assert compared.status == "ok"
        assert compared.data["paretoOptimalRunIds"] == ["run-2"]
        assert compared.data["sweep_analysis"]["bestRunId"] == "run-2"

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

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/p-100/work-items":
            return httpx.Response(200, json={"workItems": hundred_items, "total": 125})
        if req.url.path == "/api/v1/analytics/spaces/p-100/your-work":
            return httpx.Response(200, json={"assigned": hundred_items})
        if req.url.path == "/api/v1/spaces/p-100/work-items/analytics":
            return httpx.Response(
                200,
                json={"totalItems": 125, "completedItems": 25, "overdueItems": 100, "completionRate": 0.2},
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
            scope=ProjectScope(project_id="p-100", space_id="p-100", user_id="u-1"),
        )

        res_list = await handle_list_work_items(runtime, ListWorkItemsArgs(limit=100))
        serialized_list = json.dumps(res_list.data, ensure_ascii=False)
        assert len(serialized_list) < 7_000
        assert res_list.data["returned"] == 100
        assert res_list.data["truncated"] is True
        assert res_list.data["state_priority_matrix"] == {"started": {"urgent": 25, "high": 75}}
        assert "X" * 50 not in serialized_list

        res_my = await handle_get_my_work_items(
            runtime, GetMyWorkItemsArgs(project_id="p-100", limit=100)
        )
        assert len(json.dumps(res_my.data, ensure_ascii=False)) < 7_000

        await handle_get_overdue_report(runtime, ProjectRefArgs())
        await handle_get_workload_distribution(runtime, ProjectRefArgs())
        await handle_audit_project_health(runtime, ProjectRefArgs())

        titles = {(w["type"], w["title"]) for w in runtime.widgets}
        assert ("work_item_overview", "Work Items Overview") in titles
        assert ("work_item_overview", "My Work Items") in titles
        assert ("work_item_overview", "Overdue Work Items") in titles
        assert ("metric_summary", "Workload & Project Metrics") in titles
        assert ("metric_summary", "Project Health Summary") in titles


@pytest.mark.asyncio
async def test_personal_space_experiments_and_artifact_lineage_tools() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/space-personal-1/experiments":
            return httpx.Response(
                200,
                json={"experiments": [{"id": "exp-p1", "code": "EXP-01", "name": "Personal Baseline"}]},
            )
        if req.url.path == "/api/v1/spaces/space-personal-1/experiment-runs":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "run-p1",
                            "experimentId": "exp-p1",
                            "name": "seed-42",
                            "status": "completed",
                            "summaryMetrics": {"f1": 0.91},
                        }
                    ],
                    "total": 1,
                },
            )
        if req.url.path == "/api/v1/spaces/space-personal-1/experiment-artifacts":
            return httpx.Response(
                200,
                json={
                    "artifacts": [
                        {
                            "id": "art-1",
                            "name": "weights.safetensors",
                            "version": "v1",
                            "kind": "model",
                            "stage": "best",
                            "sha256": "abcdef0123456789abcdef0123456789",
                            "sizeBytes": 4096,
                            "runLinks": [{"runId": "run-p1", "role": "output"}],
                        }
                    ]
                },
            )
        if req.url.path == "/api/v1/spaces/space-personal-1/experiment-governance/capsules":
            return httpx.Response(
                200,
                json={
                    "capsules": [
                        {
                            "id": "cap-1",
                            "runId": "run-p1",
                            "completenessScore": 100,
                            "gitCommit": "a1b2c3d4e5f6",
                        }
                    ]
                },
            )
        if req.url.path == "/api/v1/spaces/space-personal-1/experiment-governance/protocols":
            return httpx.Response(
                200,
                json={"protocols": [{"id": "proto-1", "title": "Eval SOP", "version": 2, "steps": [{}]}]},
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
            scope=ProjectScope(project_id=None, space_id="space-personal-1", user_id="u-1"),
        )

        exp_res = await handle_list_experiments(runtime, ListExperimentsArgs())
        assert exp_res.status == "ok"
        assert exp_res.data["project_id"] == "space-personal-1"
        assert exp_res.data["experiment_count"] == 1
        assert exp_res.data["recent_runs"][0]["id"] == "run-p1"

        art_res = await handle_list_experiment_artifacts(
            runtime, ListExperimentArtifactsArgs(run_id="run-p1")
        )
        assert art_res.status == "ok"
        assert art_res.data["artifact_count"] == 1
        assert art_res.data["capsule_count"] == 1
        assert art_res.data["protocol_count"] == 1
        assert art_res.data["artifacts"][0]["name"] == "weights.safetensors"

    rendered = render_experiments_context(
        {
            "active_module": "experiments",
            "experiments": {
                "scope": "personal",
                "active_view": "compare",
                "selected_group_id": "exp-p1",
                "selected_run_ids": ["run-p1", "run-p2"],
            },
        }
    )
    assert len(rendered) == 1
    assert "project_agent" in rendered[0]
    assert "selected_run_ids=['run-p1', 'run-p2']" in rendered[0]


@pytest.mark.asyncio
async def test_manuscript_drift_and_hitl_experiment_co_scientist_tools() -> None:
    specs = {spec.name: spec for spec in build_experiment_tools()}
    assert specs["check_experiment_manuscript_drift"].risk_tier == "read"
    for hitl_name in (
        "propose_experiment_sweep",
        "propose_experiment_protocol",
        "sync_experiment_table_to_page",
    ):
        assert specs[hitl_name].risk_tier == "destructive"
        assert specs[hitl_name].format_confirmation({"name": "sweep-1", "code": "SOP-1", "title": "Eval"})

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/p-exp/experiment-runs/manuscript-syncs":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "sync-1",
                        "targetPath": "tables/ablation.tex",
                        "driftStatus": "new_sota_available",
                    }
                ],
            )
        if req.url.path == "/api/v1/spaces/p-exp/experiment-governance/sweeps" and req.method == "POST":
            return httpx.Response(201, json={"id": "sw-new", "method": "bayesian"})
        if req.url.path == "/api/v1/spaces/p-exp/experiment-governance/protocols" and req.method == "POST":
            return httpx.Response(201, json={"id": "proto-new", "code": "SOP-NLP-01"})
        if req.url.path == "/api/v1/spaces/p-exp/experiment-runs/sync-to-page" and req.method == "POST":
            return httpx.Response(201, json={"action": "updated", "path": "tables/ablation.tex"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        gw = HttpProjectGateway(
            base_url="http://backend.local",
            http_client=http,
            token_provider=lambda: "jwt",
        )
        runtime = ProjectToolRuntime(
            gateway=gw,
            scope=ProjectScope(project_id="p-exp", space_id="p-exp", user_id="u-1"),
        )

        drift = await handle_check_manuscript_drift(runtime, CheckManuscriptDriftArgs(page_id="pg-1"))
        assert drift.status == "ok"
        assert drift.data["drifted_count"] == 1

        sw = await handle_propose_experiment_sweep(
            runtime,
            ProposeExperimentSweepArgs(
                experiment_id="exp-1",
                name="LoRA TPE Sweep",
                objective_key="f1",
                search_space={"lr": {"type": "float", "min": 1e-5, "max": 1e-3, "log": True}},
            ),
        )
        assert sw.status == "ok"
        assert sw.data["id"] == "sw-new"

        proto = await handle_propose_experiment_protocol(
            runtime,
            ProposeExperimentProtocolArgs(
                code="sop-nlp-01",
                title="Deterministic Evaluation",
                steps=[
                    ProtocolStepInput(
                        stepNumber=1,
                        title="Seed lock",
                        commandOrAction="export PYTHONHASHSEED=42",
                        isVerified=True,
                    )
                ],
            ),
        )
        assert proto.status == "ok"
        assert proto.data["code"] == "SOP-NLP-01"

        synced = await handle_sync_experiment_table_to_page(
            runtime,
            SyncExperimentTableToPageArgs(
                page_id="pg-1",
                run_ids=["run-1", "run-2"],
                metric_keys=["f1", "loss"],
                target_path="tables/ablation.tex",
                group_by_seed=True,
            ),
        )
        assert synced.status == "ok"
        assert synced.data["action"] == "updated"
