"""Application hydration use-case and Ring 1 facade for `experiment_agent`."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from ai.agents.experiment.capabilities.application.contracts import (
    ExperimentToolRegistry,
    ExperimentToolRuntime,
)
from ai.agents.experiment.domain.models import (
    ExperimentContextSnapshot,
    ExperimentSummary,
    RunSummaryRecord,
)
from ai.agents.experiment.domain.ports import ExperimentGateway, ExperimentGatewayError
from ai.agents.experiment.domain.resolution import (
    format_experiment_context_snapshot,
    parse_active_ui_context,
    resolve_effective_space,
    resolve_experiment_ref,
)

logger = logging.getLogger(__name__)


async def hydrate_experiment_workspace(
    gateway: ExperimentGateway,
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Hydrate dual-space scope, UI selections, experiments, and focused runs through Ring 0 ports."""
    raw_ctx = state.get("raw_context")
    ctx_map = raw_ctx if isinstance(raw_ctx, Mapping) else {}
    scope = resolve_effective_space(
        space_id=state.get("space_id"),
        project_id=state.get("project_id"),
        user_id=state.get("user_id"),
        raw_context=ctx_map,
    )
    ui_ctx = parse_active_ui_context(ctx_map)
    runtime = ExperimentToolRuntime.from_state(state, gateway)
    runtime.scope = scope
    runtime.ui_context = ui_ctx

    experiments = runtime.experiments
    if not experiments:
        try:
            experiments = await gateway.groups.list_experiments(scope.effective_space_id)
        except (ExperimentGatewayError, TimeoutError, OSError) as exc:
            logger.warning("experiment_agent hydration failed to list experiments: %s", exc)
            experiments = []
        runtime.experiments = list(experiments)

    active_exp: ExperimentSummary | None = None
    target_group_id = ui_ctx.selected_group_id
    if target_group_id:
        matched = resolve_experiment_ref(target_group_id, experiments)
        if matched.ok and matched.match is not None:
            active_exp = matched.match
        else:
            try:
                active_exp = await gateway.groups.get_experiment(
                    scope.effective_space_id, target_group_id
                )
                runtime.upsert_experiment(active_exp)
            except (ExperimentGatewayError, TimeoutError, OSError) as exc:
                logger.warning(
                    "experiment_agent hydration failed for experiment %s: %s",
                    target_group_id,
                    exc,
                )
    elif len(experiments) == 1:
        active_exp = experiments[0]

    if active_exp is not None:
        runtime.active_experiment_id = active_exp.id

    active_run: RunSummaryRecord | None = None
    if not runtime.runs and (
        active_exp is not None or ui_ctx.active_run_id or ui_ctx.selected_run_ids
    ):
        tasks: list[Any] = []
        if active_exp is not None:
            tasks.append(
                gateway.runs.list_runs(
                    scope.effective_space_id,
                    filters={"experimentId": active_exp.id, "limit": 20},
                )
            )
        if ui_ctx.active_run_id:
            tasks.append(gateway.runs.get_run(scope.effective_space_id, ui_ctx.active_run_id))
        if tasks:
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            for item in outcomes:
                if isinstance(item, list):
                    for run_rec in item:
                        if isinstance(run_rec, RunSummaryRecord):
                            runtime.upsert_run(run_rec)
                elif isinstance(item, RunSummaryRecord):
                    active_run = item
                    runtime.upsert_run(item)
                elif isinstance(item, Exception):
                    logger.warning("experiment_agent run hydration warning: %s", item)

    if active_run is None and ui_ctx.active_run_id:
        active_run = next((r for r in runtime.runs if r.id == ui_ctx.active_run_id), None)

    snapshot = ExperimentContextSnapshot(
        scope=scope,
        ui_context=ui_ctx,
        experiments=tuple(runtime.experiments),
        active_experiment=active_exp,
        runs=tuple(runtime.runs),
        active_run=active_run,
    )
    snapshot_text = format_experiment_context_snapshot(snapshot)
    updates = runtime.to_state_updates()
    updates.pop("widgets", None)
    return {
        "context_snapshot_text": snapshot_text,
        **updates,
    }


class ExperimentApplication:
    """Ring 1 application facade shielding Ring 2a `workflow/` from Ring 0 ports & Ring 2b HTTP."""

    gateway_error: type[Exception] = ExperimentGatewayError

    def __init__(
        self,
        *,
        gateway: ExperimentGateway,
        tool_registry: ExperimentToolRegistry,
    ) -> None:
        self._gateway = gateway
        self._tool_registry = tool_registry

    @property
    def tool_registry(self) -> ExperimentToolRegistry:
        return self._tool_registry

    def build_runtime(self, state: Mapping[str, Any]) -> ExperimentToolRuntime:
        return ExperimentToolRuntime.from_state(state, self._gateway)

    async def hydrate(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return await hydrate_experiment_workspace(self._gateway, state)
