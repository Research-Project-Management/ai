"""HTTP adapter for `/api/v1/spaces/:spaceId/experiment-runs` CRUD, telemetry & evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.experiment.adapters.domain_mapping import map_domain_fields
from ai.agents.experiment.adapters.scope_routes import (
    ensure_dict,
    extract_dict_list,
    runs_path,
)
from ai.agents.experiment.domain.models import RunSummaryRecord
from ai.shared.gateway.transport import BackendTransport


class HttpRunsClient:
    """Implements `RunsPort` over `BackendTransport`."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_runs(
        self, space_id: str, *, filters: Mapping[str, Any] | None = None
    ) -> list[RunSummaryRecord]:
        params = dict(filters) if filters else None
        raw = await self._transport.request("GET", runs_path(space_id), params=params)
        return [
            RunSummaryRecord.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def get_run_facets(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "GET",
            runs_path(space_id, "facets"),
            params={"experimentId": experiment_id} if experiment_id else None,
        )
        return ensure_dict(raw)

    async def get_run(self, space_id: str, run_id: str) -> RunSummaryRecord:
        raw = await self._transport.request("GET", runs_path(space_id, run_id))
        return RunSummaryRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def create_run(self, space_id: str, payload: Mapping[str, Any]) -> RunSummaryRecord:
        raw = await self._transport.request("POST", runs_path(space_id), json_body=dict(payload))
        return RunSummaryRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def update_run(
        self, space_id: str, run_id: str, payload: Mapping[str, Any]
    ) -> RunSummaryRecord:
        raw = await self._transport.request(
            "PATCH", runs_path(space_id, run_id), json_body=dict(payload)
        )
        return RunSummaryRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def clone_run(
        self, space_id: str, run_id: str, payload: Mapping[str, Any] | None = None
    ) -> RunSummaryRecord:
        raw = await self._transport.request(
            "POST",
            runs_path(space_id, run_id, "clone"),
            json_body=dict(payload) if payload else {},
        )
        return RunSummaryRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def get_runs_impact(self, space_id: str, run_ids: Sequence[str]) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            runs_path(space_id, "impact"),
            json_body={"runIds": list(run_ids)},
        )
        return ensure_dict(raw)

    async def freeze_run(
        self, space_id: str, run_id: str, *, reason: str | None = None
    ) -> RunSummaryRecord:
        body: dict[str, Any] = {"reason": reason} if reason else {}
        raw = await self._transport.request(
            "POST", runs_path(space_id, run_id, "freeze"), json_body=body
        )
        return RunSummaryRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def soft_delete_run(self, space_id: str, run_id: str) -> dict[str, Any]:
        raw = await self._transport.request("DELETE", runs_path(space_id, run_id))
        return ensure_dict(raw)

    async def restore_run(self, space_id: str, run_id: str) -> RunSummaryRecord:
        raw = await self._transport.request("POST", runs_path(space_id, run_id, "restore"))
        return RunSummaryRecord.model_validate(ensure_dict(raw))

    async def get_run_metrics(
        self,
        space_id: str,
        run_id: str,
        *,
        key: str | None = None,
        max_points: int = 500,
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "GET",
            runs_path(space_id, run_id, "metrics"),
            params={"key": key, "maxPoints": max_points},
        )
        return ensure_dict(raw) if isinstance(raw, dict) else {"series": extract_dict_list(raw)}

    async def append_run_metrics(
        self, space_id: str, run_id: str, points: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            runs_path(space_id, run_id, "metrics"),
            json_body={"points": [dict(pt) for pt in points]},
        )
        return ensure_dict(raw)

    async def get_run_logs(
        self,
        space_id: str,
        run_id: str,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "GET",
            runs_path(space_id, run_id, "logs"),
            params={"level": level, "search": search, "limit": limit},
        )
        return ensure_dict(raw) if isinstance(raw, dict) else {"logs": extract_dict_list(raw)}

    async def append_run_logs(
        self, space_id: str, run_id: str, entries: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            runs_path(space_id, run_id, "logs"),
            json_body={"entries": [dict(entry) for entry in entries]},
        )
        return ensure_dict(raw)

    async def get_run_evaluations(
        self,
        space_id: str,
        run_id: str,
        *,
        kind: str | None = None,
        key: str | None = None,
        step: int | None = None,
    ) -> list[dict[str, Any]]:
        raw = await self._transport.request(
            "GET",
            runs_path(space_id, run_id, "evaluations"),
            params={"kind": kind, "key": key, "step": step},
        )
        return extract_dict_list(raw)
