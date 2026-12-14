"""Structural runtime container protocol decoupling FastAPI routers from `ai.composition.bootstrap`."""

from __future__ import annotations

from typing import Protocol

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from redis.asyncio import Redis

from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.audit import RunAuditStore
from ai.shared.contracts.health import HealthProbe
from ai.shared.contracts.input import InputGuard
from ai.shared.contracts.knowledge import KnowledgeStore
from ai.shared.contracts.knowledge_ports import (
    IngestionJobPort,
    KnowledgeIngestionPort,
    KnowledgeRetrievalPort,
)
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.output import OutputGuard
from ai.shared.contracts.rate_limit import RateLimiter
from ai.shared.contracts.run_control import RunCancellationRegistry, ThreadLeaseStore
from ai.shared.contracts.session import ContextCompactor
from ai.shared.contracts.stream import RunStreamHub
from ai.shared.extensions.commands import CommandRegistry
from ai.shared.extensions.mcp import McpSpaceRegistry
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.lifecycle import LLMLifecycle
from ai.shared.resilience.circuit_breaker import CircuitBreakerRegistry
from ai.shared.resilience.concurrency import ConcurrencyGate
from ai.shared.resilience.metrics import (
    ClassificationMetrics,
    LLMCallMetrics,
    StageExecutionMetrics,
    ToolExecutionMetrics,
)
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import TokenBudget


class RuntimeContainerPort(Protocol):
    """Read-only structural view of the lifespan runtime container consumed by `ai.api`."""

    @property
    def settings(self) -> Settings: ...

    @property
    def root_graph(self) -> CompiledStateGraph: ...

    @property
    def stateless_root_graph(self) -> CompiledStateGraph: ...

    @property
    def agent_registry(self) -> AgentRegistry: ...

    @property
    def checkpointer(self) -> BaseCheckpointSaver: ...

    @property
    def memory_store(self) -> BaseStore: ...

    @property
    def knowledge_store(self) -> KnowledgeStore: ...

    @property
    def ingestion_pipeline(self) -> KnowledgeIngestionPort: ...

    @property
    def ingestion_job_runner(self) -> IngestionJobPort: ...

    @property
    def retrieval_engine(self) -> KnowledgeRetrievalPort: ...

    @property
    def cancel_registry(self) -> RunCancellationRegistry: ...

    @property
    def rate_limiter(self) -> RateLimiter: ...

    @property
    def token_budget(self) -> TokenBudget: ...

    @property
    def llm_metrics(self) -> LLMCallMetrics: ...

    @property
    def stage_metrics(self) -> StageExecutionMetrics: ...

    @property
    def llm_lifecycle(self) -> LLMLifecycle: ...

    @property
    def byok_budget(self) -> TokenBudget: ...

    @property
    def tool_metrics(self) -> ToolExecutionMetrics: ...

    @property
    def classification_metrics(self) -> ClassificationMetrics: ...

    @property
    def circuit_breakers(self) -> CircuitBreakerRegistry: ...

    @property
    def mutation_journal(self) -> JournalStore: ...

    @property
    def shared_http_client(self) -> httpx.AsyncClient: ...

    @property
    def input_guards(self) -> tuple[InputGuard, ...]: ...

    @property
    def output_guards(self) -> tuple[OutputGuard, ...]: ...

    @property
    def health_probes(self) -> tuple[HealthProbe, ...]: ...

    @property
    def redis_client(self) -> Redis | None: ...

    @property
    def cache_redis_client(self) -> Redis | None: ...

    @property
    def thread_leases(self) -> ThreadLeaseStore: ...

    @property
    def space_memory(self) -> SpaceMemory | None: ...

    @property
    def audit_store(self) -> RunAuditStore: ...

    @property
    def stream_hub(self) -> RunStreamHub: ...

    @property
    def background_tasks(self) -> BackgroundTaskTracker: ...

    @property
    def compactor(self) -> ContextCompactor: ...

    @property
    def command_registry(self) -> CommandRegistry: ...

    @property
    def preset_registry(self) -> PresetRegistry: ...

    @property
    def skill_registry(self) -> SkillRegistry: ...

    @property
    def mcp_registry(self) -> McpSpaceRegistry: ...

    @property
    def user_rate_limiter(self) -> RateLimiter | None: ...

    @property
    def concurrency_gate(self) -> ConcurrencyGate: ...


def resolve_cache_redis(container: RuntimeContainerPort | object) -> Redis | None:
    """Return the dedicated cache Redis client when set, falling back to `redis_client`."""
    cache_client = getattr(container, "cache_redis_client", None)
    if cache_client is not None:
        return cache_client
    return getattr(container, "redis_client", None)
