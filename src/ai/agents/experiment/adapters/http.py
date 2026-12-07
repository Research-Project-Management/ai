"""Aggregate HTTP gateway adapter composing all 5 Flux Experiments sub-clients (Ring 2b)."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from ai.agents.experiment.adapters.analytics_client import HttpAnalyticsClient
from ai.agents.experiment.adapters.artifacts_client import HttpArtifactsClient
from ai.agents.experiment.adapters.governance_client import HttpGovernanceClient
from ai.agents.experiment.adapters.groups_client import HttpGroupsClient
from ai.agents.experiment.adapters.runs_client import HttpRunsClient
from ai.agents.experiment.domain.ports import (
    ArtifactsPort,
    ExperimentAnalyticsPort,
    ExperimentGatewayError,
    GovernancePort,
    GroupsPort,
    RunsPort,
)
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.gateway.transport import BackendTransport
from ai.shared.resilience.circuit_breaker import CircuitBreaker


class HttpExperimentGateway:
    """Implements `ExperimentGateway` over a single shared `BackendTransport` + `CircuitBreaker`."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
        token_provider: Callable[[], str] = get_delegation_token,
        internal_api_key: str = "",
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._transport = BackendTransport(
            base_url=base_url,
            service="Experiments",
            error_factory=ExperimentGatewayError,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            token_provider=token_provider,
            internal_api_key=internal_api_key,
            circuit_breaker=circuit_breaker,
        )
        self._groups = HttpGroupsClient(self._transport)
        self._runs = HttpRunsClient(self._transport)
        self._analytics = HttpAnalyticsClient(self._transport)
        self._artifacts = HttpArtifactsClient(self._transport)
        self._governance = HttpGovernanceClient(self._transport)

    @property
    def groups(self) -> GroupsPort:
        return self._groups

    @property
    def runs(self) -> RunsPort:
        return self._runs

    @property
    def analytics(self) -> ExperimentAnalyticsPort:
        return self._analytics

    @property
    def artifacts(self) -> ArtifactsPort:
        return self._artifacts

    @property
    def governance(self) -> GovernancePort:
        return self._governance
