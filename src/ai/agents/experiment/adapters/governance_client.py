"""HTTP adapter for `/api/v1/spaces/:spaceId/experiment-governance` endpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.experiment.adapters.domain_mapping import map_domain_fields
from ai.agents.experiment.adapters.scope_routes import (
    ensure_dict,
    extract_dict_list,
    governance_path,
)
from ai.agents.experiment.domain.models import (
    CapsuleRecord,
    ProtocolRecord,
    SweepRecord,
)
from ai.shared.gateway.transport import BackendTransport


class HttpGovernanceClient:
    """Implements `GovernancePort` over `BackendTransport` (excluding secret token issuance)."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_protocols(self, space_id: str) -> list[ProtocolRecord]:
        raw = await self._transport.request("GET", governance_path(space_id, "protocols"))
        return [
            ProtocolRecord.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def create_protocol(self, space_id: str, payload: Mapping[str, Any]) -> ProtocolRecord:
        raw = await self._transport.request(
            "POST", governance_path(space_id, "protocols"), json_body=dict(payload)
        )
        return ProtocolRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def update_protocol_steps(
        self, space_id: str, protocol_id: str, steps: Sequence[Mapping[str, Any]]
    ) -> ProtocolRecord:
        raw = await self._transport.request(
            "PATCH",
            governance_path(space_id, "protocols", protocol_id, "steps"),
            json_body={"steps": [dict(step) for step in steps]},
        )
        return ProtocolRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def delete_protocol(self, space_id: str, protocol_id: str) -> dict[str, Any]:
        raw = await self._transport.request(
            "DELETE", governance_path(space_id, "protocols", protocol_id)
        )
        return ensure_dict(raw)

    async def list_sweeps(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> list[SweepRecord]:
        raw = await self._transport.request(
            "GET",
            governance_path(space_id, "sweeps"),
            params={"experimentId": experiment_id} if experiment_id else None,
        )
        return [
            SweepRecord.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def create_sweep(self, space_id: str, payload: Mapping[str, Any]) -> SweepRecord:
        raw = await self._transport.request(
            "POST", governance_path(space_id, "sweeps"), json_body=dict(payload)
        )
        return SweepRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def ask_sweep_trial(
        self, space_id: str, sweep_id: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            governance_path(space_id, "sweeps", sweep_id, "ask"),
            json_body=dict(payload) if payload else {},
        )
        return ensure_dict(raw)

    async def get_sweep_analysis(self, space_id: str, sweep_id: str) -> dict[str, Any]:
        raw = await self._transport.request(
            "GET", governance_path(space_id, "sweeps", sweep_id, "analysis")
        )
        return ensure_dict(raw)

    async def update_sweep(
        self, space_id: str, sweep_id: str, payload: Mapping[str, Any]
    ) -> SweepRecord:
        raw = await self._transport.request(
            "PATCH", governance_path(space_id, "sweeps", sweep_id), json_body=dict(payload)
        )
        return SweepRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def delete_sweep(self, space_id: str, sweep_id: str) -> dict[str, Any]:
        raw = await self._transport.request("DELETE", governance_path(space_id, "sweeps", sweep_id))
        return ensure_dict(raw)

    async def list_capsules(
        self, space_id: str, *, run_id: str | None = None
    ) -> list[CapsuleRecord]:
        raw = await self._transport.request(
            "GET",
            governance_path(space_id, "capsules"),
            params={"runId": run_id} if run_id else None,
        )
        return [
            CapsuleRecord.model_validate(map_domain_fields(item))
            for item in extract_dict_list(raw)
        ]

    async def get_capsule_bundle(self, space_id: str, capsule_id: str) -> dict[str, Any]:
        raw = await self._transport.request(
            "GET", governance_path(space_id, "capsules", capsule_id, "bundle")
        )
        return ensure_dict(raw)

    async def create_capsule(self, space_id: str, payload: Mapping[str, Any]) -> CapsuleRecord:
        raw = await self._transport.request(
            "POST", governance_path(space_id, "capsules"), json_body=dict(payload)
        )
        return CapsuleRecord.model_validate(map_domain_fields(ensure_dict(raw)))

    async def attest_capsule(
        self, space_id: str, capsule_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        raw = await self._transport.request(
            "POST",
            governance_path(space_id, "capsules", capsule_id, "attest"),
            json_body=dict(payload),
        )
        return ensure_dict(raw)

    async def delete_capsule(self, space_id: str, capsule_id: str) -> dict[str, Any]:
        raw = await self._transport.request(
            "DELETE", governance_path(space_id, "capsules", capsule_id)
        )
        return ensure_dict(raw)

    async def list_audit_logs(
        self, space_id: str, *, entity_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        raw = await self._transport.request(
            "GET",
            governance_path(space_id, "audit-logs"),
            params={"entityId": entity_id, "limit": limit},
        )
        return extract_dict_list(raw)
