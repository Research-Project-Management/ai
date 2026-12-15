"""FastAPI dependency providers for the application runtime container."""

from fastapi import Request
from langgraph.checkpoint.base import BaseCheckpointSaver

from ai.api.kernel.container import RuntimeContainerPort
from ai.shared.config.server import ServerConfig
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.health import HealthProbe
from ai.shared.contracts.input import InputGuard
from ai.shared.contracts.knowledge import KnowledgeStore
from ai.shared.contracts.knowledge_ports import (
    IngestionJobPort,
    KnowledgeIngestionPort,
    KnowledgeRetrievalPort,
)
from ai.shared.contracts.rate_limit import RateLimiter
from ai.shared.contracts.run_control import RunCancellationRegistry
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.token_budget import TokenBudget


def get_container(request: Request) -> RuntimeContainerPort:
    """Return the runtime container attached during application startup."""
    return request.app.state.container


def get_server_config(request: Request) -> ServerConfig:
    return get_container(request).settings.server


def get_rate_limiter(request: Request) -> RateLimiter:
    return get_container(request).rate_limiter


def get_token_budget(request: Request) -> TokenBudget:
    return get_container(request).token_budget


def get_health_probes(request: Request) -> tuple[HealthProbe, ...]:
    return get_container(request).health_probes


def get_cancel_registry(request: Request) -> RunCancellationRegistry:
    return get_container(request).cancel_registry


def get_knowledge_store(request: Request) -> KnowledgeStore:
    return get_container(request).knowledge_store


def get_mutation_journal(request: Request) -> JournalStore:
    return get_container(request).mutation_journal


def get_input_guards(request: Request) -> tuple[InputGuard, ...]:
    return get_container(request).input_guards


def get_agent_registry(request: Request) -> AgentRegistry:
    return get_container(request).agent_registry


def get_checkpointer(request: Request) -> BaseCheckpointSaver:
    return get_container(request).checkpointer


def get_ingestion_pipeline(request: Request) -> KnowledgeIngestionPort:
    return get_container(request).ingestion_pipeline


def get_ingestion_job_runner(request: Request) -> IngestionJobPort:
    return get_container(request).ingestion_job_runner


def get_retrieval_engine(request: Request) -> KnowledgeRetrievalPort:
    return get_container(request).retrieval_engine
