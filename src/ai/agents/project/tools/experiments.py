"""Experiment listing, statistical comparison, provenance drift & HITL Co-Scientist tools."""

from __future__ import annotations

import asyncio
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.project.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)

_PERSONAL_SPACE_ALIASES = frozenset({"personal", "me", "user"})


async def _resolve_experiment_space_id(
    runtime: ProjectToolRuntime, explicit: str | None = None
) -> tuple[str | None, str | None]:
    """Resolve either a Project Space ID or Personal Space ID for dual-space Experiments."""
    raw = (explicit or "").strip()
    if raw.lower() in _PERSONAL_SPACE_ALIASES:
        return runtime.scope.space_id.strip() or "personal", None
    if raw:
        return await runtime.resolve_project_id(raw)
    if runtime.scope.project_id and runtime.scope.project_id.strip():
        return runtime.scope.project_id.strip(), None
    if runtime.scope.space_id and runtime.scope.space_id.strip():
        return runtime.scope.space_id.strip(), None
    pid, err = await runtime.resolve_project_id(None)
    if pid:
        return pid, None
    if err and err.startswith("No accessible projects"):
        return "personal", None
    return None, err


class ListExperimentsArgs(BaseModel):
    project_id: str | None = Field(
        default=None,
        description="Target project/space ID or name (defaults to active project).",
    )
    experiment_id: str | None = Field(
        default=None,
        description="Optional experiment UUID to scope recent runs.",
    )
    sweep_id: str | None = Field(
        default=None,
        description="Optional hyperparameter sweep UUID to filter runs.",
    )
    status: Literal["running", "completed", "failed", "cancelled"] | None = Field(
        default=None,
        description="Optional run status filter.",
    )
    starred_only: bool = Field(
        default=False,
        description="Set True to list only starred runs.",
    )
    search: str = Field(
        default="",
        description="Optional search string across run names, git branches, or devices.",
    )
    run_limit: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Maximum number of recent experiment runs to return.",
    )


class CompareExperimentRunsArgs(BaseModel):
    run_ids: list[str] = Field(
        default_factory=list,
        description="Experiment run UUIDs to compare (2-30 runs). Optional when sweep_id is provided.",
    )
    project_id: str | None = Field(
        default=None,
        description="Target project/space ID or name (defaults to active project).",
    )
    sweep_id: str | None = Field(
        default=None,
        description="Optional sweep UUID to analyze best trial and compare its runs.",
    )
    metric_directions: dict[str, Literal["minimize", "maximize"]] | None = Field(
        default=None,
        description=(
            "Optional optimization direction overrides per metric "
            "(e.g. {'val_loss': 'minimize', 'accuracy': 'maximize'})."
        ),
    )
    objective_keys: list[str] | None = Field(
        default=None,
        description="Optional subset of metric keys defining the multi-objective Pareto frontier.",
    )

    @model_validator(mode="after")
    def _require_runs_or_sweep(self) -> Self:
        clean_runs = [r.strip() for r in self.run_ids if r and r.strip()]
        has_sweep = bool(self.sweep_id and self.sweep_id.strip())
        if len(clean_runs) < 2 and not has_sweep:
            raise ValueError("Provide at least 2 `run_ids` or a `sweep_id` to compare runs.")
        return self


class ListExperimentArtifactsArgs(BaseModel):
    project_id: str | None = Field(
        default=None,
        description="Target project/space ID or 'personal' (defaults to active space/project).",
    )
    kind: Literal["dataset", "checkpoint", "notebook", "output", "model", "plot", "other"] | None = Field(
        default=None,
        description="Optional artifact kind filter.",
    )
    run_id: str | None = Field(
        default=None,
        description="Optional experiment run UUID to scope linked artifacts and capsules.",
    )


class CheckManuscriptDriftArgs(BaseModel):
    project_id: str | None = Field(
        default=None,
        description="Target project/space ID or 'personal' (defaults to active space).",
    )
    page_id: str | None = Field(
        default=None,
        description="Optional manuscript Page UUID to inspect synced LaTeX tables.",
    )
    experiment_id: str | None = Field(
        default=None,
        description="Optional Experiment UUID to check whether synced tables have drifted.",
    )
    run_id: str | None = Field(
        default=None,
        description="Optional Run UUID to check which manuscript tables cite this run.",
    )


class ProposeExperimentSweepArgs(BaseModel):
    experiment_id: str = Field(..., min_length=1, description="Experiment group UUID.")
    name: str = Field(..., min_length=1, max_length=255, description="Sweep study name.")
    objective_key: str = Field(
        ..., min_length=1, max_length=128, description="Target metric key (e.g. 'f1', 'val_loss')."
    )
    objective_direction: Literal["maximize", "minimize"] = Field(
        default="maximize",
        description="Whether to maximize or minimize objective_key.",
    )
    method: Literal["bayesian", "grid", "random", "manual"] = Field(
        default="bayesian",
        description="HPO sampler method ('bayesian' uses TPE).",
    )
    max_trials: int | None = Field(
        default=20, ge=1, le=500, description="Optional trial cap for the sweep."
    )
    search_space: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Typed search space per parameter, e.g. "
            "{'lr': {'type': 'float', 'min': 1e-5, 'max': 1e-3, 'log': True}}."
        ),
    )
    enable_asha_pruner: bool = Field(
        default=True,
        description="Enable Asynchronous Successive Halving (ASHA) early stopping.",
    )
    project_id: str | None = Field(default=None)


class ProtocolStepInput(BaseModel):
    stepNumber: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    commandOrAction: str = Field(..., min_length=1)
    expectedOutput: str | None = None
    isVerified: bool = False


class ProposeExperimentProtocolArgs(BaseModel):
    code: str = Field(..., min_length=2, max_length=32, description="Protocol short code (e.g. 'SOP-NLP-01').")
    title: str = Field(..., min_length=2, max_length=255, description="Protocol title.")
    abstract: str | None = Field(default=None, description="Concise protocol overview & assumptions.")
    doi: str | None = Field(default=None, description="Optional reference paper DOI.")
    steps: list[ProtocolStepInput] = Field(
        ..., min_length=1, description="Ordered reproducible execution steps."
    )
    project_id: str | None = Field(default=None)


class SyncExperimentTableToPageArgs(BaseModel):
    page_id: str = Field(..., min_length=1, description="Target manuscript Page UUID.")
    run_ids: list[str] = Field(..., min_length=1, description="Experiment run UUIDs to include.")
    metric_keys: list[str] = Field(..., min_length=1, description="Metric columns to export.")
    target_path: str | None = Field(
        default=None, description="Target .tex file path inside Page (e.g. 'tables/results.tex')."
    )
    style: Literal["booktabs", "ieee", "plain"] = Field(default="booktabs")
    group_by_seed: bool = Field(
        default=True,
        description="Collapse multi-seed runs into mean ± std with Welch/Bootstrap significance.",
    )
    use_siunitx: bool = Field(default=False)
    caption: str | None = Field(default=None)
    label: str | None = Field(default=None)
    project_id: str | None = Field(default=None)


async def handle_list_experiments(
    runtime: ProjectToolRuntime, args: ListExperimentsArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="list_experiments", status="error", error=err)

    experiments, (runs, total_runs) = await asyncio.gather(
        runtime.gateway.experiments.list_experiments(pid),
        runtime.gateway.experiments.list_experiment_runs(
            pid,
            experiment_id=args.experiment_id,
            sweep_id=args.sweep_id,
            status=args.status,
            search=args.search,
            starred=args.starred_only,
            limit=args.run_limit,
        ),
    )
    return ProjectToolResult(
        tool="list_experiments",
        status="ok",
        data={
            "project_id": pid,
            "experiment_count": len(experiments),
            "experiments": experiments[:30],
            "total_runs": total_runs,
            "returned_runs": len(runs),
            "runs_truncated": total_runs > len(runs),
            "recent_runs": runs,
        },
    )


async def handle_compare_experiment_runs(
    runtime: ProjectToolRuntime, args: CompareExperimentRunsArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="compare_experiment_runs", status="error", error=err)

    clean_run_ids = [r.strip() for r in args.run_ids if r and r.strip()][:30]
    sweep_analysis: dict[str, Any] | None = None

    if args.sweep_id and args.sweep_id.strip():
        sweep_analysis = await runtime.gateway.experiments.analyze_sweep(
            pid, args.sweep_id.strip()
        )
        if len(clean_run_ids) < 2 and isinstance(sweep_analysis, dict):
            sweep_obj = sweep_analysis.get("sweep")
            raw_runs = sweep_obj.get("runs") if isinstance(sweep_obj, dict) else None
            if isinstance(raw_runs, list):
                clean_run_ids = [
                    str(r["id"]).strip()
                    for r in raw_runs
                    if isinstance(r, dict) and r.get("id")
                ][:30]

    comparison: dict[str, Any] = {}
    if len(clean_run_ids) >= 2:
        comparison = await runtime.gateway.experiments.compare_experiment_runs(
            pid,
            run_ids=clean_run_ids,
            metric_directions=args.metric_directions,
            objective_keys=args.objective_keys,
        )

    payload: dict[str, Any] = {
        "project_id": pid,
        "compared_run_ids": clean_run_ids,
        **comparison,
    }
    if sweep_analysis is not None:
        payload["sweep_analysis"] = sweep_analysis
    return ProjectToolResult(tool="compare_experiment_runs", status="ok", data=payload)


async def handle_list_experiment_artifacts(
    runtime: ProjectToolRuntime, args: ListExperimentArtifactsArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="list_experiment_artifacts", status="error", error=err)

    governance_bundle = await runtime.gateway.experiments.list_experiment_artifacts(
        pid,
        kind=args.kind,
        run_id=args.run_id,
    )
    return ProjectToolResult(
        tool="list_experiment_artifacts",
        status="ok",
        data={
            "project_id": pid,
            "artifact_count": len(governance_bundle.get("artifacts", ())),
            "capsule_count": len(governance_bundle.get("capsules", ())),
            "protocol_count": len(governance_bundle.get("protocols", ())),
            **governance_bundle,
        },
    )


async def handle_check_manuscript_drift(
    runtime: ProjectToolRuntime, args: CheckManuscriptDriftArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="check_experiment_manuscript_drift", status="error", error=err)

    syncs = await runtime.gateway.experiments.list_manuscript_syncs(
        pid,
        page_id=args.page_id,
        experiment_id=args.experiment_id,
        run_id=args.run_id,
    )
    drifted = [s for s in syncs if s.get("driftStatus") and s.get("driftStatus") != "up_to_date"]
    return ProjectToolResult(
        tool="check_experiment_manuscript_drift",
        status="ok",
        data={
            "project_id": pid,
            "total_synced_tables": len(syncs),
            "drifted_count": len(drifted),
            "tables": syncs[:30],
        },
    )


async def handle_propose_experiment_sweep(
    runtime: ProjectToolRuntime, args: ProposeExperimentSweepArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="propose_experiment_sweep", status="error", error=err)

    pruner_cfg = {"enabled": args.enable_asha_pruner, "minResource": 5, "reductionFactor": 3}
    created = await runtime.gateway.experiments.create_sweep(
        pid,
        experiment_id=args.experiment_id,
        name=args.name,
        objective_key=args.objective_key,
        objective_direction=args.objective_direction,
        method=args.method,
        max_trials=args.max_trials,
        search_space=args.search_space,
        pruner_config=pruner_cfg,
    )
    return ProjectToolResult(tool="propose_experiment_sweep", status="ok", data=created)


async def handle_propose_experiment_protocol(
    runtime: ProjectToolRuntime, args: ProposeExperimentProtocolArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="propose_experiment_protocol", status="error", error=err)

    created = await runtime.gateway.experiments.create_protocol(
        pid,
        code=args.code,
        title=args.title,
        abstract=args.abstract,
        doi=args.doi,
        steps=[s.model_dump(mode="json") for s in args.steps],
    )
    return ProjectToolResult(tool="propose_experiment_protocol", status="ok", data=created)


async def handle_sync_experiment_table_to_page(
    runtime: ProjectToolRuntime, args: SyncExperimentTableToPageArgs
) -> ProjectToolResult:
    pid, err = await _resolve_experiment_space_id(runtime, args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="sync_experiment_table_to_page", status="error", error=err)

    synced = await runtime.gateway.experiments.sync_latex_to_page(
        pid,
        page_id=args.page_id,
        run_ids=args.run_ids,
        metric_keys=args.metric_keys,
        target_path=args.target_path,
        style=args.style,
        group_by_seed=args.group_by_seed,
        use_siunitx=args.use_siunitx,
        caption=args.caption,
        label=args.label,
    )
    return ProjectToolResult(tool="sync_experiment_table_to_page", status="ok", data=synced)


def _confirm_propose_sweep(args: dict[str, Any]) -> str:
    return (
        f"Create {args.get('method') or 'bayesian'} HPO sweep `{args.get('name') or ''}` "
        f"optimizing `{args.get('objective_key') or ''}` ({args.get('objective_direction') or 'maximize'})"
    )


def _confirm_propose_protocol(args: dict[str, Any]) -> str:
    steps = args.get("steps")
    step_count = len(steps) if isinstance(steps, list) else 0
    return f"Create SOP protocol `{args.get('code') or ''}: {args.get('title') or ''}` ({step_count} steps)"


def _confirm_sync_table_to_page(args: dict[str, Any]) -> str:
    path = args.get("target_path") or "tables/results.tex"
    runs = args.get("run_ids")
    run_count = len(runs) if isinstance(runs, list) else 0
    return f"Sync LaTeX table ({run_count} runs) to manuscript file `{path}`"


def build_experiment_tools() -> tuple[ProjectToolSpec, ...]:
    """Build read-only experiment analysis tools and HITL-gated experiment co-scientist actions."""
    return (
        ProjectToolSpec(
            name="list_experiments",
            description=(
                "List research experiments and recent experiment runs (hyperparameters, summary "
                "metrics, baseline/SOTA flags, status) in the active project or personal space."
            ),
            args_schema=ListExperimentsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_experiments,
        ),
        ProjectToolSpec(
            name="compare_experiment_runs",
            description=(
                "Compare 2+ experiment runs (or a hyperparameter sweep) using server-side "
                "Welford multi-seed mean±std, Welch's t-test & 95% bootstrap CIs, single-factor "
                "ablation deltas vs baseline, parameter diffs, and multi-objective Pareto frontier."
            ),
            args_schema=CompareExperimentRunsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_compare_experiment_runs,
        ),
        ProjectToolSpec(
            name="list_experiment_artifacts",
            description=(
                "List versioned experiment artifacts (datasets, checkpoints, notebooks, outputs) "
                "with input/output run lineage, ACM v1.1 reproducibility capsules, and SOP protocols."
            ),
            args_schema=ListExperimentArtifactsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_experiment_artifacts,
        ),
        ProjectToolSpec(
            name="check_experiment_manuscript_drift",
            description=(
                "Check whether LaTeX tables synced to Pages manuscripts are up-to-date or drifted "
                "(trashed source run, updated metrics, or newer SOTA run available)."
            ),
            args_schema=CheckManuscriptDriftArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_check_manuscript_drift,
        ),
        ProjectToolSpec(
            name="propose_experiment_sweep",
            description=(
                "HITL-gated co-scientist action: propose and create an active HPO sweep "
                "(Bayesian TPE + ASHA early-stopping pruner) with a typed search space."
            ),
            args_schema=ProposeExperimentSweepArgs,
            risk_tier="destructive",
            idempotent=False,
            handler=handle_propose_experiment_sweep,
            describe_confirmation=_confirm_propose_sweep,
        ),
        ProjectToolSpec(
            name="propose_experiment_protocol",
            description=(
                "HITL-gated co-scientist action: draft and register a structured multi-step "
                "SOP reproducibility protocol."
            ),
            args_schema=ProposeExperimentProtocolArgs,
            risk_tier="destructive",
            idempotent=False,
            handler=handle_propose_experiment_protocol,
            describe_confirmation=_confirm_propose_protocol,
        ),
        ProjectToolSpec(
            name="sync_experiment_table_to_page",
            description=(
                "HITL-gated co-scientist action: generate a publication-ready LaTeX results table "
                "(mean ± std with Welch/Bootstrap significance) and sync it into a Pages manuscript."
            ),
            args_schema=SyncExperimentTableToPageArgs,
            risk_tier="destructive",
            idempotent=False,
            handler=handle_sync_experiment_table_to_page,
            describe_confirmation=_confirm_sync_table_to_page,
        ),
    )
