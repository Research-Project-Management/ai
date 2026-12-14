"""Experiment run tools (`query_runs`, `inspect_run`, `log_or_update_run`, `govern_run_lifecycle`)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.experiment.capabilities.application.contracts import (
    ExperimentRiskTier,
    ExperimentToolResult,
    ExperimentToolRuntime,
    ExperimentToolSpec,
)
from ai.agents.experiment.domain.models import EvaluationKind, RunStatus
from ai.agents.experiment.domain.resolution import build_space_resource_path
from ai.shared.resilience.mutations import (
    MutationRecord,
    is_turn_journal_bound,
    record_irreversible_mutation,
    record_patch_undo,
    record_turn_mutation,
)


class QueryRunsArgs(BaseModel):
    experiment_id: str | None = Field(
        default=None, description="Optional experiment UUID, code, or name filter."
    )
    sweep_id: str | None = Field(default=None, description="Optional hyperparameter sweep ID.")
    status: RunStatus | None = Field(
        default=None,
        description="Run status filter ('running', 'completed', 'failed', 'cancelled').",
    )
    device: str | None = Field(default=None, description="Hardware/device filter (e.g. 'A100').")
    tag: str | None = Field(default=None, description="Tag filter.")
    search: str | None = Field(default=None, description="Name or keyword search query.")
    filter_expr: str | None = Field(
        default=None,
        description="Structured metric/hparam filter expression supported by Flux Experiments.",
    )
    stalled: bool | None = Field(default=None, description="Filter stalled runs.")
    starred: bool | None = Field(default=None, description="Filter starred runs.")
    benchmarks: bool | None = Field(default=None, description="Filter benchmark/SOTA runs.")
    trashed: bool | None = Field(default=None, description="Filter soft-deleted runs in trash.")
    collapse_ddp: bool = Field(
        default=True, description="Collapse distributed DDP worker ranks into logical runs."
    )
    sort_by: str | None = Field(default=None, description="Sort column or metric key.")
    sort_dir: Literal["asc", "desc"] | None = Field(default=None, description="Sort direction.")
    limit: int = Field(default=25, ge=1, le=100, description="Maximum runs to return.")
    include_facets: bool = Field(
        default=False, description="Also fetch distinct status/device/tag/metric facets."
    )


class InspectRunArgs(BaseModel):
    run_id: str | None = Field(
        default=None,
        description="Run UUID or name (defaults to active run selected in the UI).",
    )
    include_metrics: bool = Field(
        default=True, description="Include downsampled time-series metric points."
    )
    metric_key: str | None = Field(
        default=None, description="Optional specific metric key (e.g. 'val/loss')."
    )
    max_points: int = Field(
        default=200, ge=10, le=1000, description="Max LTTB downsampled points per metric series."
    )
    include_logs: bool = Field(default=False, description="Include structured stdout/stderr logs.")
    log_level: str | None = Field(default=None, description="Optional log level filter.")
    log_search: str | None = Field(default=None, description="Optional log substring filter.")
    log_limit: int = Field(default=50, ge=1, le=300, description="Maximum log lines to fetch.")
    include_evaluations: bool = Field(
        default=False,
        description="Include diagnostic evaluations (confusion matrix, ROC/PR, calibration, samples).",
    )
    evaluation_kind: EvaluationKind | None = Field(
        default=None, description="Optional evaluation kind filter."
    )


class MetricPointInput(BaseModel):
    key: str = Field(..., min_length=1)
    step: int = Field(default=0, ge=0)
    value: float


class LogEntryInput(BaseModel):
    level: Literal["debug", "info", "warn", "error"] = "info"
    message: str = Field(..., min_length=1)


class LogOrUpdateRunArgs(BaseModel):
    action: Literal["create", "update", "clone", "append_metrics", "append_logs"] = Field(
        ..., description="Run write operation to execute."
    )
    run_id: str | None = Field(
        default=None,
        description="Target run UUID or name (required for update/clone/append_metrics/append_logs).",
    )
    experiment_id: str | None = Field(
        default=None,
        description="Parent experiment UUID, code, or name (defaults to active experiment on create).",
    )
    name: str | None = Field(default=None, description="Run display name.")
    status: RunStatus | None = Field(default=None, description="Run status.")
    seed: int | None = Field(default=None, description="Random seed integer.")
    device: str | None = Field(default=None, description="Compute device label (e.g. '8xH100').")
    tags: list[str] | None = Field(default=None, description="Run tags.")
    is_baseline: bool | None = Field(default=None, description="Mark run as baseline reference.")
    is_sota: bool | None = Field(default=None, description="Mark run as SOTA benchmark reference.")
    starred: bool | None = Field(default=None, description="Star or unstar run.")
    hyperparameters: dict[str, Any] | None = Field(
        default=None, description="Hyperparameter key-value dictionary."
    )
    summary_metrics: dict[str, Any] | None = Field(
        default=None, description="Summary scalar metric key-value dictionary."
    )
    git_commit: str | None = Field(default=None, description="Git commit SHA.")
    metric_points: list[MetricPointInput] = Field(
        default_factory=list, description="Metric points for `append_metrics`."
    )
    log_entries: list[LogEntryInput] = Field(
        default_factory=list, description="Log entries for `append_logs`."
    )


class GovernRunLifecycleArgs(BaseModel):
    action: Literal["impact", "freeze", "soft_delete", "restore"] = Field(
        ...,
        description="Run governance operation (`freeze` and `soft_delete` require HITL approval).",
    )
    run_id: str | None = Field(
        default=None, description="Target run UUID or name (defaults to active UI run)."
    )
    run_ids: list[str] = Field(
        default_factory=list, description="Optional batch run IDs for `impact` inspection."
    )
    reason: str | None = Field(
        default=None, description="Optional audit reason when freezing a run."
    )


async def _handle_query_runs(
    runtime: ExperimentToolRuntime, args: QueryRunsArgs
) -> ExperimentToolResult:
    exp_id: str | None = None
    if args.experiment_id:
        exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
        if not exp_id:
            return ExperimentToolResult(tool="query_runs", status="error", error=err)

    filters: dict[str, Any] = {
        "experimentId": exp_id,
        "sweepId": args.sweep_id,
        "status": args.status,
        "device": args.device,
        "tag": args.tag,
        "search": args.search,
        "filterExpr": args.filter_expr,
        "stalled": args.stalled,
        "starred": args.starred,
        "benchmarks": args.benchmarks,
        "trashed": args.trashed,
        "collapseDdp": args.collapse_ddp,
        "sortBy": args.sort_by,
        "sortDir": args.sort_dir,
        "limit": args.limit,
    }
    clean_filters = {k: v for k, v in filters.items() if v is not None}
    runs = await runtime.gateway.runs.list_runs(runtime.space_id, filters=clean_filters)
    for run in runs:
        runtime.upsert_run(run)

    payload: dict[str, Any] = {
        "count": len(runs),
        "experiment_id": exp_id,
        "runs": [r.model_dump(mode="json") for r in runs],
    }
    if args.include_facets:
        payload["facets"] = await runtime.gateway.runs.get_run_facets(
            runtime.space_id, experiment_id=exp_id
        )

    citations = tuple(
        runtime.make_citation(
            source_id=f"run:{r.id}",
            title=f"Run {r.name}",
            snippet=f"status={r.status}, seed={r.seed}, metrics={r.summary_metrics}",
        )
        for r in runs[:5]
    )
    return ExperimentToolResult(tool="query_runs", data=payload, citations=citations)


async def _handle_inspect_run(
    runtime: ExperimentToolRuntime, args: InspectRunArgs
) -> ExperimentToolResult:
    run_id, err = await runtime.resolve_run_id(args.run_id)
    if not run_id:
        return ExperimentToolResult(tool="inspect_run", status="error", error=err)

    run = await runtime.gateway.runs.get_run(runtime.space_id, run_id)
    runtime.upsert_run(run)

    coros: dict[str, Any] = {}
    if args.include_metrics:
        coros["metrics"] = runtime.gateway.runs.get_run_metrics(
            runtime.space_id,
            run_id,
            key=args.metric_key,
            max_points=args.max_points,
        )
    if args.include_logs:
        coros["logs"] = runtime.gateway.runs.get_run_logs(
            runtime.space_id,
            run_id,
            level=args.log_level,
            search=args.log_search,
            limit=args.log_limit,
        )
    if args.include_evaluations:
        coros["evaluations"] = runtime.gateway.runs.get_run_evaluations(
            runtime.space_id,
            run_id,
            kind=args.evaluation_kind,
        )

    data: dict[str, Any] = {"run": run.model_dump(mode="json")}
    if coros:
        keys = list(coros.keys())
        values = await asyncio.gather(*(coros[k] for k in keys))
        for k, v in zip(keys, values, strict=True):
            data[k] = v

    cite = runtime.make_citation(
        source_id=f"run:{run.id}",
        title=f"Run {run.name}",
        snippet=(
            f"status={run.status}, seed={run.seed}, device={run.device or 'n/a'}, "
            f"metrics={run.summary_metrics}"
        ),
    )
    return ExperimentToolResult(tool="inspect_run", data=data, citations=(cite,))


def _build_run_body(
    args: LogOrUpdateRunArgs, *, experiment_id: str | None = None
) -> dict[str, Any]:
    mapping = {
        "experimentId": experiment_id,
        "name": args.name,
        "status": args.status,
        "seed": args.seed,
        "device": args.device,
        "tags": args.tags,
        "isBaseline": args.is_baseline,
        "isSota": args.is_sota,
        "starred": args.starred,
        "hyperparameters": args.hyperparameters,
        "summaryMetrics": args.summary_metrics,
        "gitCommit": args.git_commit,
    }
    return {k: v for k, v in mapping.items() if v is not None}


async def _handle_log_or_update_run(
    runtime: ExperimentToolRuntime, args: LogOrUpdateRunArgs
) -> ExperimentToolResult:
    if args.action == "create":
        exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
        if not exp_id:
            return ExperimentToolResult(tool="log_or_update_run", status="error", error=err)
        if not (args.name and args.name.strip()):
            return ExperimentToolResult(
                tool="log_or_update_run",
                status="error",
                error="`name` is required when creating a run.",
            )
        created = await runtime.gateway.runs.create_run(
            runtime.space_id, _build_run_body(args, experiment_id=exp_id)
        )
        runtime.upsert_run(created)
        record_turn_mutation(
            MutationRecord(
                tool="log_or_update_run",
                entity_type="experiment_run",
                entity_id=created.id,
                label=f"Created run {created.name}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=build_space_resource_path(
                    runtime.space_id, "experiment-runs", created.id
                ),
            )
        )
        return ExperimentToolResult(
            tool="log_or_update_run",
            data={"action": "create", "run": created.model_dump(mode="json")},
        )

    run_id, err = await runtime.resolve_run_id(args.run_id)
    if not run_id:
        return ExperimentToolResult(tool="log_or_update_run", status="error", error=err)

    if args.action == "clone":
        clone_body = {"name": args.name} if args.name else None
        cloned = await runtime.gateway.runs.clone_run(runtime.space_id, run_id, clone_body)
        runtime.upsert_run(cloned)
        record_turn_mutation(
            MutationRecord(
                tool="log_or_update_run",
                entity_type="experiment_run",
                entity_id=cloned.id,
                label=f"Cloned run {cloned.name} from {run_id}",
                agent="experiment",
                undo_method="DELETE",
                undo_path=build_space_resource_path(runtime.space_id, "experiment-runs", cloned.id),
            )
        )
        return ExperimentToolResult(
            tool="log_or_update_run",
            data={
                "action": "clone",
                "source_run_id": run_id,
                "run": cloned.model_dump(mode="json"),
            },
        )

    if args.action == "update":
        body = _build_run_body(args)
        if not body:
            return ExperimentToolResult(
                tool="log_or_update_run",
                status="error",
                error="Provide at least one field to update on the run.",
            )
        before = (
            await runtime.gateway.runs.get_run(runtime.space_id, run_id)
            if is_turn_journal_bound()
            else None
        )
        updated = await runtime.gateway.runs.update_run(runtime.space_id, run_id, body)
        runtime.upsert_run(updated)
        if before is not None:
            snap = {
                "name": before.name,
                "status": before.status,
                "seed": before.seed,
                "device": before.device,
                "tags": list(before.tags),
                "isBaseline": before.is_baseline,
                "isSota": before.is_sota,
                "starred": before.starred,
                "hyperparameters": before.hyperparameters,
                "summaryMetrics": before.summary_metrics,
                "gitCommit": before.git_commit,
            }
            record_patch_undo(
                tool="log_or_update_run",
                entity_type="experiment_run",
                entity_id=run_id,
                label=f"Updated run {updated.name}",
                path=build_space_resource_path(runtime.space_id, "experiment-runs", run_id),
                before_state={k: snap[k] for k in body if k in snap},
            )
        return ExperimentToolResult(
            tool="log_or_update_run",
            data={"action": "update", "run": updated.model_dump(mode="json")},
        )

    if args.action == "append_metrics":
        if not args.metric_points:
            return ExperimentToolResult(
                tool="log_or_update_run",
                status="error",
                error="`metric_points` cannot be empty for `append_metrics`.",
            )
        res = await runtime.gateway.runs.append_run_metrics(
            runtime.space_id,
            run_id,
            [pt.model_dump(mode="json") for pt in args.metric_points],
        )
        return ExperimentToolResult(
            tool="log_or_update_run",
            data={"action": "append_metrics", "run_id": run_id, **res},
        )

    if not args.log_entries:
        return ExperimentToolResult(
            tool="log_or_update_run",
            status="error",
            error="`log_entries` cannot be empty for `append_logs`.",
        )
    res = await runtime.gateway.runs.append_run_logs(
        runtime.space_id,
        run_id,
        [entry.model_dump(mode="json") for entry in args.log_entries],
    )
    return ExperimentToolResult(
        tool="log_or_update_run",
        data={"action": "append_logs", "run_id": run_id, **res},
    )


def _govern_run_risk(args: Mapping[str, Any]) -> ExperimentRiskTier:
    action = args.get("action")
    if action == "impact":
        return "read"
    if action == "restore":
        return "write"
    return "destructive"


def _describe_govern_run_confirmation(args: dict[str, Any]) -> str:
    action = args.get("action", "govern")
    target = args.get("run_id") or "selected run"
    if action == "freeze":
        return (
            f"Confirm irreversibly FREEZING run `{target}` for publication/reproducibility "
            "(frozen runs can no longer be edited)"
        )
    return f"Confirm `{action}` on experiment run `{target}`"


async def _handle_govern_run_lifecycle(
    runtime: ExperimentToolRuntime, args: GovernRunLifecycleArgs
) -> ExperimentToolResult:
    if args.action == "impact":
        explicit_ids = args.run_ids or ([args.run_id] if args.run_id else [])
        run_ids, err = await runtime.resolve_run_ids(explicit_ids, min_count=1)
        if not run_ids:
            return ExperimentToolResult(tool="govern_run_lifecycle", status="error", error=err)
        impact = await runtime.gateway.runs.get_runs_impact(runtime.space_id, run_ids)
        return ExperimentToolResult(
            tool="govern_run_lifecycle",
            data={"action": "impact", "run_ids": run_ids, "impact": impact},
        )

    run_id, err = await runtime.resolve_run_id(args.run_id)
    if not run_id:
        return ExperimentToolResult(tool="govern_run_lifecycle", status="error", error=err)

    if args.action == "freeze":
        frozen = await runtime.gateway.runs.freeze_run(runtime.space_id, run_id, reason=args.reason)
        runtime.upsert_run(frozen)
        record_irreversible_mutation(
            tool="govern_run_lifecycle",
            entity_type="experiment_run",
            entity_id=run_id,
            label=f"Froze run {frozen.name}",
            agent="experiment",
        )
        return ExperimentToolResult(
            tool="govern_run_lifecycle",
            data={"action": "freeze", "run": frozen.model_dump(mode="json")},
        )

    if args.action == "soft_delete":
        impact = await runtime.gateway.runs.get_runs_impact(runtime.space_id, [run_id])
        deleted = await runtime.gateway.runs.soft_delete_run(runtime.space_id, run_id)
        runtime.runs = [r for r in runtime.runs if r.id != run_id]
        record_turn_mutation(
            MutationRecord(
                tool="govern_run_lifecycle",
                entity_type="experiment_run",
                entity_id=run_id,
                label=f"Soft-deleted run {run_id}",
                agent="experiment",
                undo_method="POST",
                undo_path=build_space_resource_path(
                    runtime.space_id, "experiment-runs", run_id, "restore"
                ),
            )
        )
        return ExperimentToolResult(
            tool="govern_run_lifecycle",
            data={"action": "soft_delete", "run_id": run_id, "impact": impact, **deleted},
        )

    restored = await runtime.gateway.runs.restore_run(runtime.space_id, run_id)
    runtime.upsert_run(restored)
    return ExperimentToolResult(
        tool="govern_run_lifecycle",
        data={"action": "restore", "run": restored.model_dump(mode="json")},
    )


def build_runs_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return the 4 consolidated experiment run telemetry & lifecycle tools."""
    return (
        ExperimentToolSpec(
            name="query_runs",
            description=(
                "Filter, search, sort, and facet experiment runs across metrics, hyperparameters, "
                "status, devices, tags, stalled/starred/benchmark flags, and DDP groups."
            ),
            args_schema=QueryRunsArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_query_runs,
        ),
        ExperimentToolSpec(
            name="inspect_run",
            description=(
                "Inspect full details of a run including hyperparameters, summary metrics, LTTB "
                "time-series curves, logs, and diagnostic evaluations (confusion matrix, ROC/PR, calibration)."
            ),
            args_schema=InspectRunArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_inspect_run,
        ),
        ExperimentToolSpec(
            name="log_or_update_run",
            description=(
                "Create a new run, update metadata/hyperparameters/summary metrics, clone an "
                "existing run, or append metric points and log entries."
            ),
            args_schema=LogOrUpdateRunArgs,
            risk_tier="write",
            idempotent=False,
            handler=_handle_log_or_update_run,
        ),
        ExperimentToolSpec(
            name="govern_run_lifecycle",
            description=(
                "Check downstream manuscript/capsule impact of runs, freeze a run irreversibly "
                "(HITL-gated), soft-delete a run (HITL-gated), or restore a soft-deleted run."
            ),
            args_schema=GovernRunLifecycleArgs,
            risk_tier="destructive",
            idempotent=False,
            handler=_handle_govern_run_lifecycle,
            resolve_risk_tier=_govern_run_risk,
            describe_confirmation=_describe_govern_run_confirmation,
        ),
    )
