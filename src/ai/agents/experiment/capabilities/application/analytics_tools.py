"""Deterministic statistical analytics, LaTeX/Figure/Macro export, and page sync tools."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.experiment.capabilities.application.contracts import (
    ExperimentToolResult,
    ExperimentToolRuntime,
    ExperimentToolSpec,
)
from ai.agents.experiment.capabilities.application.export_tools import build_export_tools
from ai.agents.experiment.domain.models import MetricDirection


class CompareRunsArgs(BaseModel):
    run_ids: list[str] = Field(
        default_factory=list,
        description="Run UUIDs or names to compare (defaults to `selected_run_ids` in UI).",
    )
    baseline_run_id: str | None = Field(
        default=None,
        description="Optional baseline run UUID or name for delta/ablation computation.",
    )
    metric_directions: dict[str, MetricDirection] | None = Field(
        default=None,
        description="Optional per-metric optimization goal (`maximize` or `minimize`).",
    )
    objective_keys: list[str] | None = Field(
        default=None,
        description="Optional metric keys defining the multi-objective Pareto frontier.",
    )
    include_matrix: bool = Field(
        default=False,
        description="Also fetch aligned multi-run time-series matrix (`POST /metrics-matrix`).",
    )
    matrix_keys: list[str] | None = Field(
        default=None, description="Optional metric keys when `include_matrix=True`."
    )


class StatisticalRigorArgs(BaseModel):
    analysis: Literal["power_tost", "rliable", "compare_samples"] = Field(
        ...,
        description=(
            "`power_tost` (statistical power & TOST equivalence), `rliable` (Agarwal et al. IQM, "
            "optimality gap & probability of improvement), or `compare_samples` (eval sample diff)."
        ),
    )
    run_ids: list[str] = Field(
        default_factory=list,
        description="Run UUIDs or names for `power_tost` / `rliable` (defaults to UI selection).",
    )
    metric_key: str | None = Field(
        default=None, description="Target metric key (required for `power_tost` and `rliable`)."
    )
    direction: MetricDirection | None = Field(
        default=None, description="Optimization direction for `rliable` (`maximize` or `minimize`)."
    )
    baseline_method: str | None = Field(
        default=None, description="Optional baseline method group label for `rliable`."
    )
    relative_margin_pct: float | None = Field(
        default=None, description="Equivalence margin percentage for `power_tost` (e.g. 1.0)."
    )
    target_power: float | None = Field(
        default=None, description="Target statistical power for `power_tost` (e.g. 0.8)."
    )
    baseline_run_id: str | None = Field(
        default=None, description="Baseline run ID/name for `compare_samples`."
    )
    candidate_run_id: str | None = Field(
        default=None, description="Candidate run ID/name for `compare_samples`."
    )
    sample_key: str | None = Field(
        default=None, description="Optional evaluation key for `compare_samples`."
    )
    slice_name: str | None = Field(
        default=None, description="Optional data slice filter for `compare_samples`."
    )


async def _handle_compare_runs(
    runtime: ExperimentToolRuntime, args: CompareRunsArgs
) -> ExperimentToolResult:
    run_ids, err = await runtime.resolve_run_ids(args.run_ids, min_count=2)
    if not run_ids:
        return ExperimentToolResult(tool="compare_runs", status="error", error=err)

    baseline_id: str | None = None
    if args.baseline_run_id:
        baseline_id, b_err = await runtime.resolve_run_id(args.baseline_run_id)
        if not baseline_id:
            return ExperimentToolResult(tool="compare_runs", status="error", error=b_err)

    compare_body: dict[str, Any] = {"runIds": run_ids}
    if baseline_id:
        compare_body["baselineRunId"] = baseline_id
    if args.metric_directions:
        compare_body["metricDirections"] = dict(args.metric_directions)
    if args.objective_keys:
        compare_body["objectiveKeys"] = list(args.objective_keys)

    if args.include_matrix:
        matrix_body: dict[str, Any] = {"runIds": run_ids}
        if args.matrix_keys:
            matrix_body["keys"] = list(args.matrix_keys)
        comparison, matrix = await asyncio.gather(
            runtime.gateway.analytics.compare_runs(runtime.space_id, compare_body),
            runtime.gateway.analytics.get_metrics_matrix(runtime.space_id, matrix_body),
        )
        data = {"run_ids": run_ids, "comparison": comparison, "metrics_matrix": matrix}
    else:
        comparison = await runtime.gateway.analytics.compare_runs(runtime.space_id, compare_body)
        data = {"run_ids": run_ids, "comparison": comparison}

    cite = runtime.make_citation(
        source_id=f"compare:{','.join(run_ids[:4])}",
        title=f"Deterministic Comparison ({len(run_ids)} runs)",
        snippet=f"Compared runs {', '.join(run_ids[:4])} via Welford/Ablation/Pareto engine.",
    )
    return ExperimentToolResult(tool="compare_runs", data=data, citations=(cite,))


async def _handle_statistical_rigor(
    runtime: ExperimentToolRuntime, args: StatisticalRigorArgs
) -> ExperimentToolResult:
    if args.analysis == "compare_samples":
        if not args.baseline_run_id or not args.candidate_run_id:
            return ExperimentToolResult(
                tool="analyze_statistical_rigor",
                status="error",
                error="`baseline_run_id` and `candidate_run_id` are required for `compare_samples`.",
            )
        base_id, b_err = await runtime.resolve_run_id(args.baseline_run_id)
        cand_id, c_err = await runtime.resolve_run_id(args.candidate_run_id)
        if not base_id or not cand_id:
            return ExperimentToolResult(
                tool="analyze_statistical_rigor",
                status="error",
                error=b_err or c_err,
            )
        body = {
            k: v
            for k, v in {
                "baselineRunId": base_id,
                "candidateRunId": cand_id,
                "key": args.sample_key,
                "slice": args.slice_name,
            }.items()
            if v is not None
        }
        diff = await runtime.gateway.analytics.compare_eval_samples(runtime.space_id, body)
        cite = runtime.make_citation(
            source_id=f"samples:{base_id}:{cand_id}",
            title="Evaluation Sample Comparison",
            snippet=f"Baseline={base_id} vs Candidate={cand_id}",
        )
        return ExperimentToolResult(
            tool="analyze_statistical_rigor",
            data={"analysis": "compare_samples", "result": diff},
            citations=(cite,),
        )

    if not (args.metric_key and args.metric_key.strip()):
        return ExperimentToolResult(
            tool="analyze_statistical_rigor",
            status="error",
            error=f"`metric_key` is required for `{args.analysis}`.",
        )
    run_ids, err = await runtime.resolve_run_ids(args.run_ids, min_count=2)
    if not run_ids:
        return ExperimentToolResult(tool="analyze_statistical_rigor", status="error", error=err)

    metric_key = args.metric_key.strip()
    if args.analysis == "power_tost":
        body = {
            k: v
            for k, v in {
                "runIds": run_ids,
                "metricKey": metric_key,
                "relativeMarginPct": args.relative_margin_pct,
                "targetPower": args.target_power,
            }.items()
            if v is not None
        }
        result = await runtime.gateway.analytics.analyze_power_tost(runtime.space_id, body)
    else:
        body = {
            k: v
            for k, v in {
                "runIds": run_ids,
                "metricKey": metric_key,
                "direction": args.direction,
                "baselineMethod": args.baseline_method,
            }.items()
            if v is not None
        }
        result = await runtime.gateway.analytics.analyze_rliable(runtime.space_id, body)

    cite = runtime.make_citation(
        source_id=f"{args.analysis}:{metric_key}",
        title=f"{args.analysis.upper()} Rigor Analysis ({metric_key})",
        snippet=f"Evaluated {len(run_ids)} runs on metric `{metric_key}`.",
    )
    return ExperimentToolResult(
        tool="analyze_statistical_rigor",
        data={
            "analysis": args.analysis,
            "metric_key": metric_key,
            "run_ids": run_ids,
            "result": result,
        },
        citations=(cite,),
    )


def build_analytics_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return the 5 deterministic statistical analytics, LaTeX export, and page sync tools."""
    return (
        ExperimentToolSpec(
            name="compare_runs",
            description=(
                "Deterministically compare 2+ runs (multi-seed Welford mean/std/CI, ablation delta "
                "vs baseline, multi-objective Pareto frontier, and optional aligned time-series matrix)."
            ),
            args_schema=CompareRunsArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_compare_runs,
        ),
        ExperimentToolSpec(
            name="analyze_statistical_rigor",
            description=(
                "Run deterministic statistical rigor tests: `power_tost` (statistical power & TOST "
                "equivalence), `rliable` (IQM, optimality gap, probability of improvement), or "
                "`compare_samples` (sample-level evaluation regressions/improvements)."
            ),
            args_schema=StatisticalRigorArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_statistical_rigor,
        ),
        *build_export_tools(),
    )
