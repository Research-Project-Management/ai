"""Read-only Experiment & Run comparison tools (`list_experiments`, `compare_experiment_runs`)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.project.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)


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


async def handle_list_experiments(
    runtime: ProjectToolRuntime, args: ListExperimentsArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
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
    pid, err = await runtime.resolve_project_id(args.project_id)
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


def build_experiment_tools() -> tuple[ProjectToolSpec, ...]:
    """Build read-only experiment listing and Welford/Ablation/Pareto run comparison tools."""
    return (
        ProjectToolSpec(
            name="list_experiments",
            description=(
                "List research experiments and recent experiment runs (hyperparameters, summary "
                "metrics, baseline/SOTA flags, status) in the project."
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
                "Welford multi-seed mean±std, single-factor ablation deltas vs baseline, "
                "parameter diffs, and multi-objective Pareto frontier."
            ),
            args_schema=CompareExperimentRunsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_compare_experiment_runs,
        ),
    )
