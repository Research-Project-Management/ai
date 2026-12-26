"""Runtime, tool specification, and registry contracts for `experiment_agent` (Ring 1 — App)."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai.agents.experiment.domain.models import (
    ActiveExperimentsUIContext,
    ExperimentScope,
    ExperimentSummary,
    RunSummaryRecord,
)
from ai.agents.experiment.domain.ports import ExperimentGateway, ExperimentGatewayError
from ai.agents.experiment.domain.resolution import (
    parse_active_ui_context,
    resolve_effective_space,
    resolve_experiment_ref,
    resolve_run_ref,
)
from ai.shared.citations.snippets import format_citation_snippet
from ai.shared.contracts.citation import CitationItem
from ai.shared.workflow.registry import ToolRegistry

ExperimentRiskTier = Literal["read", "write", "destructive"]


def _restore_models[T: BaseModel](raw_list: Any, cls: type[T]) -> list[T]:
    if not isinstance(raw_list, list | tuple):
        return []
    return [cls.model_validate(item) for item in raw_list if isinstance(item, dict)]


@dataclass
class ExperimentToolRuntime:
    """Mutable per-turn execution context holding entity caches, exported assets, and widgets."""

    gateway: ExperimentGateway
    scope: ExperimentScope
    ui_context: ActiveExperimentsUIContext = field(default_factory=ActiveExperimentsUIContext)
    experiments: list[ExperimentSummary] = field(default_factory=list)
    runs: list[RunSummaryRecord] = field(default_factory=list)
    exported_assets: list[dict[str, Any]] = field(default_factory=list)
    widgets: list[dict[str, Any]] = field(default_factory=list)
    active_experiment_id: str | None = None
    active_run_id: str | None = None

    @property
    def space_id(self) -> str:
        return self.scope.effective_space_id

    async def get_experiments(self, *, refresh: bool = False) -> list[ExperimentSummary]:
        if refresh or not self.experiments:
            self.experiments = await self.gateway.groups.list_experiments(self.space_id)
        return self.experiments

    async def get_runs(
        self,
        *,
        experiment_id: str | None = None,
        refresh: bool = False,
    ) -> list[RunSummaryRecord]:
        if refresh or not self.runs:
            filters = {"experimentId": experiment_id} if experiment_id else None
            fetched = await self.gateway.runs.list_runs(self.space_id, filters=filters)
            for run in fetched:
                self.upsert_run(run)
        if experiment_id:
            filtered = [r for r in self.runs if r.experiment_id == experiment_id]
            if filtered:
                return filtered
        return self.runs

    def upsert_experiment(self, exp: ExperimentSummary) -> None:
        self.active_experiment_id = exp.id
        for idx, existing in enumerate(self.experiments):
            if existing.id == exp.id:
                self.experiments[idx] = exp
                return
        self.experiments.append(exp)

    def upsert_run(self, run: RunSummaryRecord) -> None:
        self.active_run_id = run.id
        if run.experiment_id:
            self.active_experiment_id = self.active_experiment_id or run.experiment_id
        for idx, existing in enumerate(self.runs):
            if existing.id == run.id:
                self.runs[idx] = run
                return
        self.runs.append(run)

    def record_exported_asset(self, asset: dict[str, Any]) -> None:
        key = (asset.get("kind"), asset.get("label") or asset.get("metric_key"))
        for idx, existing in enumerate(self.exported_assets):
            if (existing.get("kind"), existing.get("label") or existing.get("metric_key")) == key:
                self.exported_assets[idx] = asset
                return
        self.exported_assets.append(asset)

    def add_widget(self, widget: dict[str, Any]) -> None:
        w_key = (widget.get("type"), widget.get("title"))
        for idx, existing in enumerate(self.widgets):
            if (existing.get("type"), existing.get("title")) == w_key:
                self.widgets[idx] = widget
                return
        self.widgets.append(widget)

    def make_citation(
        self,
        *,
        source_id: str,
        title: str,
        snippet: str,
    ) -> CitationItem:
        return CitationItem(
            source_id=source_id.strip() or "experiment",
            title=title.strip() or "Flux Experiment",
            snippet=format_citation_snippet(snippet, max_chars=260),
        )

    async def resolve_experiment_id(
        self, explicit: str | None = None
    ) -> tuple[str | None, str | None]:
        raw = (explicit or "").strip()
        if not raw:
            fallback = self.ui_context.selected_group_id or self.active_experiment_id
            if fallback:
                raw = fallback.strip()

        experiments = await self.get_experiments()
        if raw:
            matched = resolve_experiment_ref(raw, experiments)
            if matched.ok and matched.match is not None:
                self.active_experiment_id = matched.match.id
                return matched.match.id, None
            if matched.ambiguous:
                return None, matched.error
            try:
                fetched = await self.gateway.groups.get_experiment(self.space_id, raw)
                self.upsert_experiment(fetched)
                return fetched.id, None
            except ExperimentGatewayError:
                # Direct backend lookup failed; surface the entity-resolver diagnostic.
                return None, matched.error or f"Experiment '{raw}' was not found."

        if len(experiments) == 1:
            self.active_experiment_id = experiments[0].id
            return experiments[0].id, None
        if not experiments:
            return None, "No experiments exist in this space yet."
        choices = ", ".join(f"{e.code or e.name} ({e.id})" for e in experiments[:6])
        return None, (
            f"Multiple experiments available ({choices}). Specify `experiment_id`, code, or name."
        )

    async def resolve_run_id(self, explicit: str | None = None) -> tuple[str | None, str | None]:
        raw = (explicit or "").strip()
        if not raw:
            if self.ui_context.active_run_id:
                raw = self.ui_context.active_run_id.strip()
            elif len(self.ui_context.selected_run_ids) == 1:
                raw = self.ui_context.selected_run_ids[0].strip()
            elif self.active_run_id:
                raw = self.active_run_id.strip()

        if not raw:
            return None, "Specify `run_id` or select an active run in the Experiments space."

        runs = await self.get_runs(experiment_id=self.ui_context.selected_group_id)
        matched = resolve_run_ref(raw, runs)
        if matched.ok and matched.match is not None:
            self.active_run_id = matched.match.id
            return matched.match.id, None
        if matched.ambiguous:
            return None, matched.error
        try:
            fetched = await self.gateway.runs.get_run(self.space_id, raw)
            self.upsert_run(fetched)
            return fetched.id, None
        except ExperimentGatewayError:
            # Direct backend lookup failed; surface the entity-resolver diagnostic.
            return None, matched.error or f"Run '{raw}' was not found."

    async def resolve_run_ids(
        self,
        explicit: Sequence[str] | None = None,
        *,
        min_count: int = 1,
    ) -> tuple[list[str], str | None]:
        candidates = [r.strip() for r in (explicit or ()) if isinstance(r, str) and r.strip()]
        if not candidates:
            if self.ui_context.selected_run_ids:
                candidates = list(self.ui_context.selected_run_ids)
            elif self.ui_context.active_run_id and min_count <= 1:
                candidates = [self.ui_context.active_run_id]

        if len(candidates) < min_count:
            return [], (
                f"At least {min_count} run ID(s) are required (none supplied and fewer than "
                f"{min_count} selected in UI)."
            )

        runs = await self.get_runs(experiment_id=self.ui_context.selected_group_id)
        resolved: list[str] = []
        seen: set[str] = set()
        for raw_ref in candidates:
            matched = resolve_run_ref(raw_ref, runs)
            if matched.ambiguous:
                return [], matched.error
            if matched.ok and matched.match is not None:
                rid = matched.match.id
            else:
                rid = raw_ref
            if rid not in seen:
                seen.add(rid)
                resolved.append(rid)
        if resolved:
            self.active_run_id = resolved[0]
        return resolved, None

    @classmethod
    def from_state(
        cls, state: Mapping[str, Any], gateway: ExperimentGateway
    ) -> ExperimentToolRuntime:
        """Reconstruct turn-scoped `ExperimentToolRuntime` from LangGraph state."""
        raw_ctx = state.get("raw_context")
        ctx_map = raw_ctx if isinstance(raw_ctx, Mapping) else {}
        scope = resolve_effective_space(
            space_id=state.get("effective_space_id") or state.get("space_id"),
            user_id=state.get("user_id"),
            raw_context=ctx_map,
        )
        ui_ctx = parse_active_ui_context(ctx_map)
        raw_sel_group = state.get("selected_group_id")
        raw_act_run = state.get("active_run_id")
        raw_sel_runs = state.get("selected_run_ids")
        if raw_sel_group or raw_act_run or raw_sel_runs:
            ui_ctx = ActiveExperimentsUIContext(
                active_view=ui_ctx.active_view,
                selected_group_id=str(raw_sel_group) if raw_sel_group else ui_ctx.selected_group_id,
                active_run_id=str(raw_act_run) if raw_act_run else ui_ctx.active_run_id,
                selected_run_ids=tuple(raw_sel_runs)
                if isinstance(raw_sel_runs, list | tuple) and raw_sel_runs
                else ui_ctx.selected_run_ids,
            )
        return cls(
            gateway=gateway,
            scope=scope,
            ui_context=ui_ctx,
            experiments=_restore_models(state.get("experiments_cache"), ExperimentSummary),
            runs=_restore_models(state.get("runs_cache"), RunSummaryRecord),
            exported_assets=[
                dict(item)
                for item in (state.get("exported_assets") or ())
                if isinstance(item, dict)
            ],
            widgets=[dict(item) for item in (state.get("widgets") or ()) if isinstance(item, dict)],
            active_experiment_id=(
                str(state["active_experiment_id"])
                if state.get("active_experiment_id")
                else ui_ctx.selected_group_id
            ),
            active_run_id=(
                str(state["active_run_id"]) if state.get("active_run_id") else ui_ctx.active_run_id
            ),
        )

    def to_state_updates(self) -> dict[str, Any]:
        """Serialize mutable runtime caches, active entity IDs, and exported assets to state."""
        return {
            "effective_space_id": self.scope.effective_space_id,
            "scope_type": self.scope.scope_type,
            "space_id": self.scope.space_id,
            "selected_group_id": self.ui_context.selected_group_id,
            "active_experiment_id": self.active_experiment_id,
            "active_run_id": self.active_run_id,
            "selected_run_ids": list(self.ui_context.selected_run_ids),
            "experiments_cache": [e.model_dump(mode="json") for e in self.experiments],
            "runs_cache": [r.model_dump(mode="json") for r in self.runs],
            "exported_assets": list(self.exported_assets),
            "widgets": list(self.widgets),
        }


class ExperimentToolResult(BaseModel):
    """Normalized execution output returned by every `experiment_agent` tool."""

    model_config = ConfigDict(frozen=True)

    tool: str
    status: Literal["ok", "error", "rejected"] = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[CitationItem, ...] = ()


class ExperimentToolSpec(BaseModel):
    """Tool specification pairing schema, action-aware risk tier, handler, and HITL formatter."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    args_schema: type[BaseModel]
    risk_tier: ExperimentRiskTier
    idempotent: bool
    handler: Callable[..., Awaitable[ExperimentToolResult]]
    describe_confirmation: Callable[[dict[str, Any]], str] | None = None
    resolve_risk_tier: Callable[[Mapping[str, Any]], ExperimentRiskTier] | None = None

    @field_validator("handler")
    @classmethod
    def _require_async_handler(
        cls, handler: Callable[..., Awaitable[ExperimentToolResult]]
    ) -> Callable[..., Awaitable[ExperimentToolResult]]:
        if not inspect.iscoroutinefunction(handler):
            raise ValueError("Experiment tool handler must be async")
        return handler

    def effective_risk_tier(self, validated_args: Mapping[str, Any]) -> ExperimentRiskTier:
        """Resolve per-action risk tier for consolidated multi-action tools."""
        if self.resolve_risk_tier is not None:
            return self.resolve_risk_tier(validated_args)
        return self.risk_tier

    def format_confirmation(self, validated_args: dict[str, Any]) -> str:
        """Render human-readable HITL confirmation summary."""
        if self.describe_confirmation is not None:
            return self.describe_confirmation(validated_args)
        return f"Confirm executing experiment action `{self.name}`"


class ExperimentToolRegistry(ToolRegistry[ExperimentToolSpec]):
    """Ordered catalog of `experiment_agent` tools."""

    label = "experiment"
