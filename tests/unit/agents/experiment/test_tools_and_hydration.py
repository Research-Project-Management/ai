"""Unit tests for Ring 1 (`application/`) hydration, 16 deep tools, risk tiers, and Saga Undo."""

from __future__ import annotations

from typing import Any

import pytest
from tests.unit.agents.experiment.fake_gateway import FakeExperimentGateway

from ai.agents.experiment.application.contracts import (
    ExperimentToolResult,
    ExperimentToolRuntime,
)
from ai.agents.experiment.application.registry import (
    build_default_experiment_tool_registry,
)
from ai.agents.experiment.application.service import ExperimentApplication
from ai.agents.experiment.domain.models import ExperimentSummary, RunSummaryRecord
from ai.agents.experiment.prompting.prompts import build_planner_prompt
from ai.shared.resilience.mutations import MemoryJournal, bind_turn_journal


async def _invoke(
    runtime: ExperimentToolRuntime,
    tool_name: str,
    raw_args: dict[str, Any],
) -> ExperimentToolResult:
    reg = build_default_experiment_tool_registry()
    spec = reg.get(tool_name)
    assert spec is not None, f"Missing tool {tool_name}"
    validated = spec.args_schema.model_validate(raw_args)
    return await spec.handler(runtime, validated)


def test_registry_exposes_exact_16_deep_tools_and_excludes_unsafe_endpoints() -> None:
    reg = build_default_experiment_tool_registry()
    assert len(reg.specs) == 16
    forbidden = {"permanent_delete", "empty_trash", "issue_token", "create_token", "presign_upload"}
    assert reg.names.isdisjoint(forbidden)

    # Action-sensitive HITL risk tiers
    manage_exp = reg.get("manage_experiment")
    assert manage_exp is not None
    assert manage_exp.effective_risk_tier({"action": "create"}) == "write"
    assert manage_exp.effective_risk_tier({"action": "soft_delete"}) == "destructive"

    gov_run = reg.get("govern_run_lifecycle")
    assert gov_run is not None
    assert gov_run.effective_risk_tier({"action": "impact"}) == "read"
    assert gov_run.effective_risk_tier({"action": "restore"}) == "write"
    assert gov_run.effective_risk_tier({"action": "freeze"}) == "destructive"
    assert gov_run.effective_risk_tier({"action": "soft_delete"}) == "destructive"

    capsules = reg.get("manage_reproducibility_capsules")
    assert capsules is not None
    assert capsules.effective_risk_tier({"action": "list"}) == "read"
    assert capsules.effective_risk_tier({"action": "create", "freeze_source_run": False}) == "write"
    assert (
        capsules.effective_risk_tier({"action": "create", "freeze_source_run": True})
        == "destructive"
    )
    assert capsules.effective_risk_tier({"action": "attest"}) == "destructive"


def test_planner_uses_experiment_tools_only_for_matching_user_intent() -> None:
    prompt = build_planner_prompt(
        "compare_runs, analyze_statistical_rigor, export_experiment_assets", step=1, max_steps=5
    )

    assert "when the user asks to compare runs" in prompt
    assert "only when the request needs power/TOST" in prompt
    assert "only when the user asks to create/export" in prompt
    assert "smallest relevant tool set" in prompt


@pytest.mark.asyncio
async def test_hydration_and_ui_selection_defaults() -> None:
    gw = FakeExperimentGateway()
    gw.seed_experiment(
        "proj-1",
        ExperimentSummary(
            id="exp-1",
            code="EXP-01",
            name="MoE Routing Study",
            hypothesis="Load-balanced top-2 routing lowers perplexity.",
        ),
    )
    gw.seed_run(
        "proj-1",
        RunSummaryRecord(
            id="run-1",
            experiment_id="exp-1",
            name="moe-seed-1",
            seed=1,
            summary_metrics={"accuracy": 0.935},
        ),
    )
    gw.seed_run(
        "proj-1",
        RunSummaryRecord(
            id="run-2",
            experiment_id="exp-1",
            name="moe-seed-2",
            seed=2,
            summary_metrics={"accuracy": 0.947},
        ),
    )

    application = ExperimentApplication(
        gateway=gw,
        tool_registry=build_default_experiment_tool_registry(),
    )
    state: dict[str, Any] = {
        "space_id": "proj-1",
        "space_type": "project",
        "user_id": "user-1",
        "raw_context": {
            "active_module": "experiments",
            "experiments": {
                "active_view": "compare",
                "selected_group_id": "exp-1",
                "active_run_id": "run-1",
                "selected_run_ids": ["run-1", "run-2"],
            },
        },
    }
    hydrated = await application.hydrate(state)
    assert hydrated["space_id"] == "proj-1"
    assert hydrated["space_type"] == "project"
    assert "EXP-01" in hydrated["context_snapshot_text"]

    merged_state = {**state, **hydrated}
    runtime = application.build_runtime(merged_state)

    # `compare_runs` with omitted `run_ids` automatically uses UI `selected_run_ids`!
    cmp_res = await _invoke(runtime, "compare_runs", {"include_matrix": True})
    assert cmp_res.status == "ok"
    assert cmp_res.data["run_ids"] == ["run-1", "run-2"]
    assert cmp_res.data["comparison"]["welford"]["accuracy"]["mean"] == 0.941
    assert "metrics_matrix" in cmp_res.data

    # `export_experiment_assets` caches LaTeX snippet in `runtime.exported_assets`
    exp_res = await _invoke(
        runtime,
        "export_experiment_assets",
        {"asset_kind": "latex_table", "metric_keys": ["accuracy"], "style": "booktabs"},
    )
    assert exp_res.status == "ok"
    assert "\\toprule" in exp_res.data["latex"]
    assert len(runtime.exported_assets) == 1


@pytest.mark.asyncio
async def test_all_16_tools_personal_vs_project_scope_and_saga_journal() -> None:
    gw = FakeExperimentGateway()
    journal = MemoryJournal()

    # 1. Personal Space blocks work_item links cleanly while allowing library paper search
    personal_rt = ExperimentToolRuntime.from_state(
            {
                "space_id": "personal-space-1",
                "space_type": "personal",
                "user_id": "u-1",
                "raw_context": {"space_type": "personal"},
            },
        gw,
    )
    papers_res = await _invoke(
        personal_rt, "manage_experiment_links", {"action": "search_papers", "search": "Attention"}
    )
    assert papers_res.status == "ok"
    assert papers_res.data["count"] == 1

    blocked_wi = await _invoke(
        personal_rt, "manage_experiment_links", {"action": "search_work_items"}
    )
    assert blocked_wi.status == "error"
    assert "Project Space" in (blocked_wi.error or "")

    # 2. Project Space full lifecycle across Groups, Runs, Analytics, and Governance with Saga Undo
    project_rt = ExperimentToolRuntime.from_state(
        {"space_id": "proj-9", "space_type": "project", "user_id": "u-1"},
        gw,
    )
    with bind_turn_journal(journal, space_id="proj-9", trace_id="trace-exp-1"):
        c_exp = await _invoke(
            project_rt,
            "manage_experiment",
            {
                "action": "create",
                "code": "EXP-09",
                "name": "KV Cache Quantization",
                "domain": "systems",
                "hypothesis": "INT4 KV cache retains >99% accuracy.",
            },
        )
        assert c_exp.status == "ok"
        exp_id = c_exp.data["experiment"]["id"]

        u_exp = await _invoke(
            project_rt,
            "manage_experiment",
            {"action": "update", "experiment_id": "EXP-09", "conclusion_status": "validated"},
        )
        assert u_exp.status == "ok"

        list_exp = await _invoke(
            project_rt, "list_experiments", {"experiment_id": "EXP-09", "include_impact": True}
        )
        assert list_exp.status == "ok"
        assert "impact" in list_exp.data

        c_run1 = await _invoke(
            project_rt,
            "log_or_update_run",
            {
                "action": "create",
                "experiment_id": "EXP-09",
                "name": "fp16-baseline",
                "seed": 1,
                "is_baseline": True,
                "summary_metrics": {"accuracy": 0.94},
            },
        )
        r1_id = c_run1.data["run"]["id"]

        c_run2 = await _invoke(
            project_rt,
            "log_or_update_run",
            {"action": "clone", "run_id": r1_id, "name": "int4-candidate"},
        )
        r2_id = c_run2.data["run"]["id"]

        _ = await _invoke(
            project_rt,
            "log_or_update_run",
            {
                "action": "append_metrics",
                "run_id": r2_id,
                "metric_points": [{"key": "accuracy", "step": 100, "value": 0.942}],
            },
        )
        _ = await _invoke(
            project_rt,
            "log_or_update_run",
            {
                "action": "append_logs",
                "run_id": r2_id,
                "log_entries": [{"level": "info", "message": "Eval finished"}],
            },
        )

        q_runs = await _invoke(
            project_rt, "query_runs", {"experiment_id": "EXP-09", "include_facets": True}
        )
        assert q_runs.data["count"] == 2
        assert "facets" in q_runs.data

        insp = await _invoke(
            project_rt,
            "inspect_run",
            {
                "run_id": r2_id,
                "include_metrics": True,
                "include_logs": True,
                "include_evaluations": True,
            },
        )
        assert insp.status == "ok"
        assert len(insp.data["metrics"]["points"]) == 1
        assert len(insp.data["logs"]["entries"]) == 1

        # Statistical rigor (power_tost, rliable, compare_samples)
        tost = await _invoke(
            project_rt,
            "analyze_statistical_rigor",
            {"analysis": "power_tost", "run_ids": [r1_id, r2_id], "metric_key": "accuracy"},
        )
        assert tost.data["result"]["achievedPower"] == 0.91

        rliable = await _invoke(
            project_rt,
            "analyze_statistical_rigor",
            {"analysis": "rliable", "run_ids": [r1_id, r2_id], "metric_key": "accuracy"},
        )
        assert rliable.data["result"]["iqm"] == 0.9412

        samples = await _invoke(
            project_rt,
            "analyze_statistical_rigor",
            {
                "analysis": "compare_samples",
                "baseline_run_id": r1_id,
                "candidate_run_id": r2_id,
            },
        )
        assert samples.data["result"]["improvedCount"] == 18

        # Drift check & Page sync
        drift = await _invoke(project_rt, "check_page_drift", {"page_id": "page-1"})
        assert drift.data["stale_count"] == 1

        synced = await _invoke(
            project_rt,
            "sync_assets_to_page",
            {
                "sync_kind": "latex_table",
                "page_id": "page-1",
                "run_ids": [r1_id, r2_id],
                "metric_keys": ["accuracy"],
                "target_file_path": "tables/kv.tex",
            },
        )
        assert synced.data["synced"] is True

        # Work-item link
        linked = await _invoke(
            project_rt,
            "manage_experiment_links",
            {"action": "link_work_item", "work_item_id": "wi-1", "experiment_id": exp_id},
        )
        assert linked.status == "ok"

        # Governance: Artifacts, Protocols, Sweeps, Capsules, Run soft-delete/restore
        art = await _invoke(
            project_rt,
            "manage_artifacts_and_lineage",
            {"action": "create", "kind": "checkpoint", "name": "kv-int4-ckpt"},
        )
        art_id = art.data["artifact"]["id"]
        _ = await _invoke(
            project_rt,
            "manage_artifacts_and_lineage",
            {"action": "promote_stage", "artifact_id": art_id, "stage": "production"},
        )
        _ = await _invoke(
            project_rt,
            "manage_artifacts_and_lineage",
            {"action": "link_run", "artifact_id": art_id, "run_id": r2_id, "role": "output"},
        )

        prot = await _invoke(
            project_rt,
            "manage_protocols",
            {
                "action": "create",
                "code": "PROT-9",
                "title": "Quantization Protocol",
                "steps": [{"order": 1, "title": "Calibrate scales"}],
            },
        )
        assert prot.status == "ok"

        sw = await _invoke(
            project_rt,
            "manage_sweeps",
            {
                "action": "create",
                "experiment_id": "EXP-09",
                "name": "GroupSize Sweep",
                "objective_key": "accuracy",
            },
        )
        sw_id = sw.data["sweep"]["id"]
        ask = await _invoke(project_rt, "manage_sweeps", {"action": "ask_trial", "sweep_id": sw_id})
        assert "suggestedParams" in ask.data["trial"]
        ana = await _invoke(project_rt, "manage_sweeps", {"action": "analysis", "sweep_id": sw_id})
        assert "parameterImportance" in ana.data["analysis"]

        cap = await _invoke(
            project_rt,
            "manage_reproducibility_capsules",
            {"action": "create", "run_id": r2_id, "name": "INT4 Repro Capsule"},
        )
        cap_id = cap.data["capsule"]["id"]
        bundle = await _invoke(
            project_rt,
            "manage_reproducibility_capsules",
            {"action": "inspect_bundle", "capsule_id": cap_id},
        )
        assert bundle.data["bundle"]["roCrateVersion"] == "1.1"
        att = await _invoke(
            project_rt,
            "manage_reproducibility_capsules",
            {
                "action": "attest",
                "capsule_id": cap_id,
                "observed_metrics": {"accuracy": 0.941},
                "checksums_passed": True,
            },
        )
        assert att.data["attestation"]["verified"] is True

        sdel = await _invoke(
            project_rt, "govern_run_lifecycle", {"action": "soft_delete", "run_id": r2_id}
        )
        assert sdel.status == "ok"

    recorded = journal.list_mutations("proj-9", "trace-exp-1")
    assert len(recorded) >= 10
    assert all(m.agent == "experiment" for m in recorded)
    # Soft-deleted run undo action restores via POST .../restore
    assert recorded[-1].undo_method == "POST"
    assert recorded[-1].undo_path.endswith(f"/experiment-runs/{r2_id}/restore")
