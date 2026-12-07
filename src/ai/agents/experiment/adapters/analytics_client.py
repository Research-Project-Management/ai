"""HTTP adapter for deterministic statistics, rigor tests, LaTeX exports, and manuscript sync."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.agents.experiment.adapters.scope_routes import (
    ensure_dict,
    extract_dict_list,
    runs_path,
)
from ai.shared.gateway.transport import BackendTransport


class HttpAnalyticsClient:
    """Implements `ExperimentAnalyticsPort` over `BackendTransport`."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def compare_runs(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "compare"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def get_metrics_matrix(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "metrics-matrix"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def analyze_power_tost(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "power-tost"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def analyze_rliable(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "rliable"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def compare_eval_samples(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "compare-samples"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def export_latex_table(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "export-latex"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def export_figure(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "export-figure"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def export_macros(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "export-macros"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def list_manuscript_syncs(
        self,
        space_id: str,
        *,
        page_id: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        raw = await self._transport.request(
            "GET",
            runs_path(space_id, "manuscript-syncs"),
            params={"pageId": page_id, "experimentId": experiment_id, "runId": run_id},
        )
        return extract_dict_list(raw)

    async def sync_table_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "sync-to-page"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def sync_figure_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "sync-figure-to-page"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def sync_macros_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST", runs_path(space_id, "sync-macros-to-page"), json_body=dict(payload)
        )
        return ensure_dict(raw)

    async def sync_all_page_artifacts(
        self, space_id: str, *, page_id: str
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            runs_path(space_id, "sync-all-page-artifacts"),
            json_body={"pageId": page_id},
        )
        return ensure_dict(raw)
