"""HTTP adapter for `/api/v1/spaces/:spaceId/experiments` endpoints (Ring 2b — Driven Adapter)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.agents.experiment.adapters.domain_mapping import map_domain_fields
from ai.agents.experiment.adapters.scope_routes import (
    ensure_dict,
    experiments_path,
    extract_dict_list,
)
from ai.agents.experiment.domain.models import ExperimentSummary, WorkItemLinkRecord
from ai.shared.gateway.transport import BackendTransport


class HttpGroupsClient:
    """Implements `GroupsPort` over `BackendTransport`."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_experiments(
        self,
        space_id: str,
        *,
        include_deleted: bool = False,
        paper_ref_id: str | None = None,
    ) -> list[ExperimentSummary]:
        params: dict[str, Any] = {}
        if include_deleted:
            params["includeDeleted"] = "true"
        if paper_ref_id:
            params["paperRefId"] = paper_ref_id
        raw = await self._transport.request("GET", experiments_path(space_id), params=params)
        return [
            ExperimentSummary.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def get_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary:
        raw = await self._transport.request("GET", experiments_path(space_id, experiment_id))
        return ExperimentSummary.model_validate(map_domain_fields(ensure_dict(raw)))

    async def get_experiment_impact(self, space_id: str, experiment_id: str) -> dict[str, Any]:
        raw = await self._transport.request(
            "GET", experiments_path(space_id, experiment_id, "impact")
        )
        return ensure_dict(raw)

    async def create_experiment(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> ExperimentSummary:
        raw = await self._transport.request(
            "POST", experiments_path(space_id), json_body=dict(payload)
        )
        return ExperimentSummary.model_validate(map_domain_fields(ensure_dict(raw)))

    async def update_experiment(
        self, space_id: str, experiment_id: str, payload: Mapping[str, Any]
    ) -> ExperimentSummary:
        raw = await self._transport.request(
            "PATCH", experiments_path(space_id, experiment_id), json_body=dict(payload)
        )
        return ExperimentSummary.model_validate(map_domain_fields(ensure_dict(raw)))

    async def soft_delete_experiment(self, space_id: str, experiment_id: str) -> dict[str, Any]:
        raw = await self._transport.request("DELETE", experiments_path(space_id, experiment_id))
        return ensure_dict(raw)

    async def restore_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary:
        raw = await self._transport.request(
            "POST", experiments_path(space_id, experiment_id, "restore")
        )
        return ExperimentSummary.model_validate(map_domain_fields(ensure_dict(raw)))

    async def search_library_papers(
        self, space_id: str, *, search: str | None = None
    ) -> list[dict[str, Any]]:
        raw = await self._transport.request(
            "GET",
            experiments_path(space_id, "library-papers"),
            params={"search": search} if search else None,
        )
        return extract_dict_list(raw)

    async def search_work_items(
        self, space_id: str, *, search: str | None = None
    ) -> list[dict[str, Any]]:
        raw = await self._transport.request(
            "GET",
            experiments_path(space_id, "work-items"),
            params={"search": search} if search else None,
        )
        return extract_dict_list(raw)

    async def list_work_item_links(
        self,
        space_id: str,
        *,
        work_item_id: str | None = None,
        entity_id: str | None = None,
    ) -> list[WorkItemLinkRecord]:
        raw = await self._transport.request(
            "GET",
            experiments_path(space_id, "work-item-links"),
            params={"workItemId": work_item_id, "entityId": entity_id},
        )
        return [
            WorkItemLinkRecord.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def create_work_item_link(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> WorkItemLinkRecord:
        raw = await self._transport.request(
            "POST",
            experiments_path(space_id, "work-item-links"),
            json_body=dict(payload),
        )
        return WorkItemLinkRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def delete_work_item_link(
        self, space_id: str, *, work_item_id: str, entity_id: str
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "DELETE",
            experiments_path(space_id, "work-item-links"),
            params={"workItemId": work_item_id, "entityId": entity_id},
        )
        return ensure_dict(raw)
