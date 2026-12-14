"""Unit tests for Ring 0 (`domain/`) pure resolution & Ring 2b (`adapters/`) HTTP transport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai.agents.experiment.adapters.http import HttpExperimentGateway
from ai.agents.experiment.domain.models import (
    ActiveExperimentsUIContext,
    ExperimentContextSnapshot,
    ExperimentSummary,
    ProtocolRecord,
    RunSummaryRecord,
    SweepRecord,
)
from ai.agents.experiment.domain.ports import ExperimentGatewayError
from ai.agents.experiment.domain.resolution import (
    build_space_resource_path,
    format_experiment_context_snapshot,
    parse_active_ui_context,
    resolve_effective_space,
    resolve_experiment_ref,
    resolve_protocol_ref,
    resolve_run_ref,
    resolve_sweep_ref,
)


def test_resolve_effective_space_dual_space_aliasing() -> None:
    """Dual-space resolver handles `personal`, `user_id` match, and explicit `project_id`."""
    personal_by_flag = resolve_effective_space(
        space_id="user-42",
        project_id=None,
        user_id="user-42",
        raw_context={"scope_type": "personal"},
    )
    assert personal_by_flag.scope_type == "personal"
    assert personal_by_flag.effective_space_id == "personal"
    assert personal_by_flag.project_id is None

    personal_by_uid = resolve_effective_space(
        space_id="user-42",
        project_id=None,
        user_id="user-42",
        raw_context={},
    )
    assert personal_by_uid.scope_type == "personal"
    assert personal_by_uid.effective_space_id == "personal"

    project_scope = resolve_effective_space(
        space_id="proj-uuid-99",
        project_id="proj-uuid-99",
        user_id="user-42",
        raw_context={"scope_type": "project"},
    )
    assert project_scope.scope_type == "project"
    assert project_scope.effective_space_id == "proj-uuid-99"
    assert project_scope.project_id == "proj-uuid-99"


def test_parse_active_ui_context_accepts_snake_and_camel_case() -> None:
    ui = parse_active_ui_context(
        {
            "experiments": {
                "activeView": "compare",
                "selectedGroupId": "exp-1",
                "activeRunId": "run-2",
                "selectedRunIds": ["run-1", "run-2"],
            }
        }
    )
    assert ui == ActiveExperimentsUIContext(
        active_view="compare",
        selected_group_id="exp-1",
        active_run_id="run-2",
        selected_run_ids=("run-1", "run-2"),
    )


def test_entity_resolution_by_uuid_code_name_substring_and_ambiguity() -> None:
    experiments = [
        ExperimentSummary(id="uuid-1", code="EXP-01", name="Sparse Attention Baseline"),
        ExperimentSummary(id="uuid-2", code="EXP-02", name="FlashAttention v3 Ablation"),
        ExperimentSummary(id="uuid-3", code="EXP-03", name="FlashAttention v2 Ablation"),
    ]
    assert resolve_experiment_ref("uuid-1", experiments).match == experiments[0]
    assert resolve_experiment_ref("exp-02", experiments).match == experiments[1]
    assert resolve_experiment_ref("sparse attention", experiments).match == experiments[0]

    ambig = resolve_experiment_ref("FlashAttention", experiments)
    assert ambig.ambiguous is True
    assert not ambig.ok
    assert "FlashAttention" in (ambig.error or "")

    runs = [RunSummaryRecord(id="r-1", experiment_id="uuid-1", name="seed-42-a100")]
    assert resolve_run_ref("seed-42", runs).match == runs[0]

    sweeps = [SweepRecord(id="sw-1", experiment_id="uuid-1", name="LR Bayesian Sweep")]
    assert resolve_sweep_ref("bayesian", sweeps).match == sweeps[0]

    protocols = [ProtocolRecord(id="pr-1", code="PROT-01", title="Repro Checklist")]
    assert resolve_protocol_ref("prot-01", protocols).match == protocols[0]


def test_snapshot_formatter_respects_token_ceiling_and_encodes_uris() -> None:
    scope = resolve_effective_space(
        space_id="proj-1", project_id="proj-1", user_id="u-1", raw_context={}
    )
    exps = tuple(
        ExperimentSummary(
            id=f"exp-{i}",
            code=f"EXP-{i:02d}",
            name=f"Long Experiment Title Number {i} " * 4,
            hypothesis="Hypothesis text " * 20,
        )
        for i in range(20)
    )
    snap = ExperimentContextSnapshot(
        scope=scope,
        ui_context=ActiveExperimentsUIContext(
            active_view="runs",
            selected_group_id="exp-0",
            active_run_id="run-0",
            selected_run_ids=("run-0", "run-1"),
        ),
        experiments=exps,
        active_experiment=exps[0],
        runs=(
            RunSummaryRecord(
                id="run-0",
                experiment_id="exp-0",
                name="baseline-seed1",
                is_baseline=True,
                summary_metrics={"accuracy": 0.9421},
            ),
        ),
        active_run=RunSummaryRecord(
            id="run-0",
            experiment_id="exp-0",
            name="baseline-seed1",
            is_baseline=True,
            summary_metrics={"accuracy": 0.9421},
        ),
    )
    text = format_experiment_context_snapshot(snap)
    assert len(text) <= 2500
    assert "selected_run_ids" in text
    assert (
        build_space_resource_path("space/with slash", "experiment-runs", "run 1")
        == "/api/v1/spaces/space%2Fwith%20slash/experiment-runs/run%201"
    )


@pytest.mark.asyncio
async def test_http_experiment_gateway_unwraps_envelope_and_translates_errors() -> None:
    seen: list[tuple[str, str, str | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("Authorization")))
        if request.url.path.endswith("/experiments"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": [
                        {
                            "id": "exp-10",
                            "code": "EXP-10",
                            "name": "Kernel Fusion",
                            "domain": "systems",
                            "conclusionStatus": "validated",
                            "runCount": 4,
                        }
                    ],
                    "timestamp": "2026-12-07T00:00:00Z",
                },
            )
        if request.url.path.endswith("/compare"):
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {"runIds": body["runIds"], "paretoFrontier": ["r1"]},
                },
            )
        if request.url.path.endswith("/page-syncs"):
            assert dict(request.url.params) == {"pageId": "pg-1", "experimentId": "exp-1"}
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": [{"runId": "r1", "status": "synced"}],
                },
            )
        return httpx.Response(403, json={"message": "Viewer role cannot mutate experiments"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        gw = HttpExperimentGateway(
            base_url="http://backend.test",
            http_client=client,
            token_provider=lambda: "jwt-user-token",
            internal_api_key="internal-secret",
        )
        exps = await gw.groups.list_experiments("personal")
        assert len(exps) == 1
        assert exps[0].code == "EXP-10"
        assert exps[0].conclusion_status == "validated"

        cmp_res = await gw.analytics.compare_runs("personal", {"runIds": ["r1", "r2"]})
        assert cmp_res["paretoFrontier"] == ["r1"]

        syncs = await gw.analytics.list_page_syncs(
            "personal", page_id="pg-1", experiment_id="exp-1"
        )
        assert syncs == [{"runId": "r1", "status": "synced"}]

        with pytest.raises(ExperimentGatewayError) as exc_info:
            await gw.runs.freeze_run("personal", "r1")
        assert exc_info.value.status_code == 403
        assert "Viewer role" in exc_info.value.detail

    assert seen[0] == ("GET", "/api/v1/spaces/personal/experiments", "Bearer jwt-user-token")
    assert seen[2] == (
        "GET",
        "/api/v1/spaces/personal/experiment-runs/page-syncs",
        "Bearer jwt-user-token",
    )
