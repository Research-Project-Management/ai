"""HTTP `ProjectGateway`: one shared transport feeding area sub-clients."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from ai.agents.project.gateway.analytics_client import AnalyticsClient
from ai.agents.project.gateway.contracts import ProjectGatewayError
from ai.agents.project.gateway.experiments_client import ExperimentsClient
from ai.agents.project.gateway.planning_client import PlanningClient
from ai.agents.project.gateway.projects_client import ProjectsClient
from ai.agents.project.gateway.work_items_client import WorkItemsClient
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.gateway.transport import BackendTransport
from ai.shared.resilience.circuit_breaker import CircuitBreaker


class HttpProjectGateway:
    """Flux NestJS Project & Experiments APIs exposed as typed domain ports."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
        token_provider: Callable[[], str] = get_delegation_token,
        internal_api_key: str = "",
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        transport = BackendTransport(
            base_url=base_url,
            service="Project",
            error_factory=ProjectGatewayError,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            token_provider=token_provider,
            internal_api_key=internal_api_key,
            circuit_breaker=circuit_breaker,
        )
        self.projects = ProjectsClient(transport)
        self.work_items = WorkItemsClient(transport)
        self.analytics = AnalyticsClient(transport)
        self.planning = PlanningClient(transport)
        self.experiments = ExperimentsClient(transport)
