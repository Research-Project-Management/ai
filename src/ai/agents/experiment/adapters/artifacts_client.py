"""HTTP adapter for `/api/v1/spaces/:spaceId/experiment-artifacts` and run lineage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.agents.experiment.adapters.domain_mapping import map_domain_fields
from ai.agents.experiment.adapters.scope_routes import (
    artifacts_path,
    ensure_dict,
    extract_dict_list,
)
from ai.agents.experiment.domain.models import ArtifactRecord
from ai.shared.gateway.transport import BackendTransport


class HttpArtifactsClient:
    """Implements `ArtifactsPort` over `BackendTransport`."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_artifacts(
        self, space_id: str, *, kind: str | None = None
    ) -> list[ArtifactRecord]:
        raw = await self._transport.request(
            "GET",
            artifacts_path(space_id),
            params={"kind": kind} if kind else None,
        )
        return [
            ArtifactRecord.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def get_artifact(self, space_id: str, artifact_id: str) -> dict[str, Any]:
        raw = await self._transport.request("GET", artifacts_path(space_id, artifact_id))
        return ensure_dict(raw)

    async def create_artifact(self, space_id: str, payload: Mapping[str, Any]) -> ArtifactRecord:
        raw = await self._transport.request(
            "POST", artifacts_path(space_id), json_body=dict(payload)
        )
        return ArtifactRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def update_artifact_stage(
        self, space_id: str, artifact_id: str, *, stage: str
    ) -> ArtifactRecord:
        raw = await self._transport.request(
            "PATCH",
            artifacts_path(space_id, artifact_id, "stage"),
            json_body={"stage": stage},
        )
        return ArtifactRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def soft_delete_artifact(self, space_id: str, artifact_id: str) -> dict[str, Any]:
        raw = await self._transport.request("DELETE", artifacts_path(space_id, artifact_id))
        return ensure_dict(raw)

    async def link_artifact_to_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            artifacts_path(space_id, artifact_id, "links"),
            json_body={"runId": run_id, "role": role},
        )
        return ensure_dict(raw)

    async def unlink_artifact_from_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "DELETE",
            artifacts_path(space_id, artifact_id, "links"),
            params={"runId": run_id, "role": role},
        )
        return ensure_dict(raw)
