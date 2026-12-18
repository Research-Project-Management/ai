"""Publication asset export, page drift check, and Flux Page sync tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.experiment.application.contracts import (
    ExperimentToolResult,
    ExperimentToolRuntime,
    ExperimentToolSpec,
)
from ai.agents.experiment.domain.models import (
    FigureFormat,
    LatexTableStyle,
    MetricDirection,
)
from ai.shared.resilience.mutations import record_irreversible_mutation


class ExportAssetsArgs(BaseModel):
    asset_kind: Literal["latex_table", "figure", "macros"] = Field(
        ..., description="Publication asset format to generate deterministically from Backend."
    )
    run_ids: list[str] = Field(
        default_factory=list,
        description="Run UUIDs or names to include (defaults to UI `selected_run_ids`).",
    )
    metric_keys: list[str] = Field(
        default_factory=list,
        description="Metric keys for `latex_table` or `macros`.",
    )
    metric_key: str | None = Field(
        default=None, description="Single metric key for `figure` export."
    )
    style: LatexTableStyle = Field(
        default="booktabs", description="LaTeX table style (`booktabs`, `ieee`, `plain`)."
    )
    figure_format: FigureFormat = Field(
        default="pgfplots", description="Figure format (`pgfplots` or `svg`)."
    )
    caption: str | None = Field(default=None, description="Optional LaTeX table/figure caption.")
    label: str | None = Field(default=None, description="Optional LaTeX `\\label{...}` identifier.")
    x_label: str | None = Field(default=None, description="Optional X-axis label for figures.")
    y_label: str | None = Field(default=None, description="Optional Y-axis label for figures.")
    highlight_best: bool = Field(default=True, description="Bold best values in LaTeX tables.")
    group_by_seed: bool = Field(
        default=True, description="Aggregate multi-seed runs as `mean ± std`."
    )
    use_siunitx: bool = Field(default=False, description="Format numbers with LaTeX `siunitx`.")
    include_significance: bool = Field(
        default=True, description="Annotate statistical significance markers."
    )
    metric_directions: dict[str, MetricDirection] | None = Field(
        default=None, description="Per-metric optimization direction."
    )
    precision: int | None = Field(
        default=None, ge=1, le=8, description="Decimal precision for LaTeX `\\newcommand` macros."
    )


class CheckPageDriftArgs(BaseModel):
    page_id: str | None = Field(default=None, description="Optional target Flux Page ID.")
    experiment_id: str | None = Field(
        default=None, description="Optional experiment UUID, code, or name."
    )
    run_id: str | None = Field(default=None, description="Optional run UUID or name.")


class SyncAssetsToPageArgs(BaseModel):
    sync_kind: Literal["latex_table", "figure", "macros", "sync_all_page_artifacts"] = Field(
        ..., description="Type of publication asset sync to write into Flux Pages."
    )
    page_id: str = Field(..., min_length=1, description="Destination Flux Page UUID.")
    target_file_path: str | None = Field(
        default=None,
        description="Target `.tex` or figure file path inside the Page directory (e.g. `tables/main.tex`).",
    )
    run_ids: list[str] = Field(
        default_factory=list,
        description="Run UUIDs or names (required unless `sync_all_page_artifacts`).",
    )
    metric_keys: list[str] = Field(
        default_factory=list, description="Metric keys for `latex_table` or `macros`."
    )
    metric_key: str | None = Field(default=None, description="Metric key for `figure` sync.")
    style: LatexTableStyle = "booktabs"
    figure_format: FigureFormat = "pgfplots"
    caption: str | None = None
    label: str | None = None
    group_by_seed: bool = True
    highlight_best: bool = True
    precision: int | None = Field(default=None, ge=1, le=8)


async def _handle_export_assets(
    runtime: ExperimentToolRuntime, args: ExportAssetsArgs
) -> ExperimentToolResult:
    run_ids, err = await runtime.resolve_run_ids(args.run_ids, min_count=1)
    if not run_ids:
        return ExperimentToolResult(tool="export_experiment_assets", status="error", error=err)

    if args.asset_kind == "latex_table":
        if not args.metric_keys:
            return ExperimentToolResult(
                tool="export_experiment_assets",
                status="error",
                error="`metric_keys` is required for `latex_table` export.",
            )
        body = {
            k: v
            for k, v in {
                "runIds": run_ids,
                "metricKeys": list(args.metric_keys),
                "style": args.style,
                "caption": args.caption,
                "label": args.label,
                "highlightBest": args.highlight_best,
                "groupBySeed": args.group_by_seed,
                "useSiunitx": args.use_siunitx,
                "includeSignificance": args.include_significance,
                "metricDirections": args.metric_directions,
            }.items()
            if v is not None
        }
        exported = await runtime.gateway.analytics.export_latex_table(runtime.space_id, body)
    elif args.asset_kind == "figure":
        target_metric = (
            args.metric_key or (args.metric_keys[0] if args.metric_keys else "")
        ).strip()
        if not target_metric:
            return ExperimentToolResult(
                tool="export_experiment_assets",
                status="error",
                error="`metric_key` is required for `figure` export.",
            )
        body = {
            k: v
            for k, v in {
                "runIds": run_ids,
                "metricKey": target_metric,
                "format": args.figure_format,
                "caption": args.caption,
                "label": args.label,
                "xLabel": args.x_label,
                "yLabel": args.y_label,
                "groupBySeed": args.group_by_seed,
            }.items()
            if v is not None
        }
        exported = await runtime.gateway.analytics.export_figure(runtime.space_id, body)
    else:
        body = {
            k: v
            for k, v in {
                "runIds": run_ids,
                "metricKeys": list(args.metric_keys) if args.metric_keys else None,
                "precision": args.precision,
            }.items()
            if v is not None
        }
        exported = await runtime.gateway.analytics.export_macros(runtime.space_id, body)

    asset_record = {
        "kind": args.asset_kind,
        "label": args.label or args.metric_key or ",".join(args.metric_keys[:3]),
        "run_ids": run_ids,
        "payload": exported,
    }
    runtime.record_exported_asset(asset_record)
    return ExperimentToolResult(
        tool="export_experiment_assets",
        data={"asset_kind": args.asset_kind, "run_ids": run_ids, **exported},
    )


async def _handle_check_page_drift(
    runtime: ExperimentToolRuntime, args: CheckPageDriftArgs
) -> ExperimentToolResult:
    exp_id: str | None = None
    if args.experiment_id:
        exp_id, err = await runtime.resolve_experiment_id(args.experiment_id)
        if not exp_id:
            return ExperimentToolResult(tool="check_page_drift", status="error", error=err)
    run_id: str | None = None
    if args.run_id:
        run_id, r_err = await runtime.resolve_run_id(args.run_id)
        if not run_id:
            return ExperimentToolResult(tool="check_page_drift", status="error", error=r_err)

    syncs = await runtime.gateway.analytics.list_page_syncs(
        runtime.space_id,
        page_id=args.page_id,
        experiment_id=exp_id,
        run_id=run_id,
    )
    stale_count = sum(
        1
        for item in syncs
        if bool(item.get("isStale") or item.get("stale") or item.get("drifted"))
        or (item.get("driftStatus") is not None and item.get("driftStatus") != "up_to_date")
    )
    return ExperimentToolResult(
        tool="check_page_drift",
        data={"count": len(syncs), "stale_count": stale_count, "syncs": syncs},
    )


def _describe_sync_confirmation(args: dict[str, Any]) -> str:
    kind = args.get("sync_kind", "assets")
    page_id = args.get("page_id", "")
    target = args.get("target_file_path") or "page directory"
    return f"Confirm syncing `{kind}` into Page `{page_id}` (`{target}`)"


async def _handle_sync_assets_to_page(
    runtime: ExperimentToolRuntime, args: SyncAssetsToPageArgs
) -> ExperimentToolResult:
    if args.sync_kind == "sync_all_page_artifacts":
        res = await runtime.gateway.analytics.sync_all_page_artifacts(
            runtime.space_id, page_id=args.page_id
        )
        record_irreversible_mutation(
            tool="sync_assets_to_page",
            entity_type="page_sync",
            entity_id=args.page_id,
            label=f"Synced all experiment artifacts into Page {args.page_id}",
            agent="experiment",
        )
        return ExperimentToolResult(
            tool="sync_assets_to_page",
            data={"sync_kind": args.sync_kind, "page_id": args.page_id, **res},
        )

    run_ids, err = await runtime.resolve_run_ids(args.run_ids, min_count=1)
    if not run_ids:
        return ExperimentToolResult(tool="sync_assets_to_page", status="error", error=err)

    common = {
        "pageId": args.page_id,
        "runIds": run_ids,
        "targetFilePath": args.target_file_path,
        "targetPath": args.target_file_path,
    }
    if args.sync_kind == "latex_table":
        if not args.metric_keys:
            return ExperimentToolResult(
                tool="sync_assets_to_page",
                status="error",
                error="`metric_keys` is required when syncing `latex_table`.",
            )
        payload = {
            k: v
            for k, v in {
                **common,
                "metricKeys": list(args.metric_keys),
                "style": args.style,
                "caption": args.caption,
                "label": args.label,
                "groupBySeed": args.group_by_seed,
                "highlightBest": args.highlight_best,
            }.items()
            if v is not None
        }
        res = await runtime.gateway.analytics.sync_table_to_page(runtime.space_id, payload)
    elif args.sync_kind == "figure":
        target_metric = (
            args.metric_key or (args.metric_keys[0] if args.metric_keys else "")
        ).strip()
        if not target_metric:
            return ExperimentToolResult(
                tool="sync_assets_to_page",
                status="error",
                error="`metric_key` is required when syncing `figure`.",
            )
        payload = {
            k: v
            for k, v in {
                **common,
                "metricKey": target_metric,
                "format": args.figure_format,
                "caption": args.caption,
                "label": args.label,
                "groupBySeed": args.group_by_seed,
            }.items()
            if v is not None
        }
        res = await runtime.gateway.analytics.sync_figure_to_page(runtime.space_id, payload)
    else:
        payload = {
            k: v
            for k, v in {
                **common,
                "metricKeys": list(args.metric_keys) if args.metric_keys else None,
                "precision": args.precision,
            }.items()
            if v is not None
        }
        res = await runtime.gateway.analytics.sync_macros_to_page(runtime.space_id, payload)

    record_irreversible_mutation(
        tool="sync_assets_to_page",
        entity_type="page_sync",
        entity_id=args.page_id,
        label=f"Synced {args.sync_kind} into Page {args.page_id}",
        agent="experiment",
    )
    return ExperimentToolResult(
        tool="sync_assets_to_page",
        data={"sync_kind": args.sync_kind, "page_id": args.page_id, "run_ids": run_ids, **res},
    )


def build_export_tools() -> tuple[ExperimentToolSpec, ...]:
    """Return LaTeX/figure/macro export, drift audit, and Flux Page sync tools."""
    return (
        ExperimentToolSpec(
            name="export_experiment_assets",
            description=(
                "Generate publication-ready LaTeX `booktabs`/`ieee` tables, `pgfplots`/`svg` "
                "figures, or `\\newcommand` metric macros without writing to Pages."
            ),
            args_schema=ExportAssetsArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_export_assets,
        ),
        ExperimentToolSpec(
            name="check_page_drift",
            description=(
                "Audit page sync bindings between Experiments and Flux Pages to detect stale "
                "or drifted tables, figures, and metric macros."
            ),
            args_schema=CheckPageDriftArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_check_page_drift,
        ),
        ExperimentToolSpec(
            name="sync_assets_to_page",
            description=(
                "Write or refresh an exported LaTeX table, figure, macro file, or all bound "
                "artifacts directly into a Flux Page (HITL-confirmed cross-module write)."
            ),
            args_schema=SyncAssetsToPageArgs,
            risk_tier="destructive",
            idempotent=False,
            handler=_handle_sync_assets_to_page,
            describe_confirmation=_describe_sync_confirmation,
        ),
    )
