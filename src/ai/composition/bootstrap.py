"""Application bootstrap and lifespan resource wiring."""

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin

import httpx
from fastapi import FastAPI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError

from ai.agents.editor.adapters.gateway.contracts import EditorGateway
from ai.agents.experiment.domain.ports import ExperimentGateway
from ai.agents.library.adapters.gateway.contracts import LibraryGateway
from ai.agents.project.adapters.gateway.contracts import ProjectGateway
from ai.agents.rag.capabilities.ingestion.job_runner import IngestionJobRunner
from ai.agents.rag.capabilities.ingestion.job_store import build_ingestion_job_store
from ai.agents.rag.capabilities.ingestion.parsers import ParserRegistry
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.ingestion.queue import RedisIngestionQueue
from ai.agents.rag.capabilities.retrieval.contracts import Reranker
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.audit.contracts import RunAuditStore
from ai.audit.persistence.store import MemoryAuditStore, create_audit_store
from ai.composition.builder import InfraBundle, build_agents, build_models, enter_infra
from ai.observability.metrics import (
    ClassificationMetrics,
    LLMCallMetrics,
    StageExecutionMetrics,
    ToolExecutionMetrics,
)
from ai.orchestrator.commands import CommandRegistry
from ai.orchestrator.context.budget import SlidingWindowContextPolicy
from ai.orchestrator.context.history.compact import NullCompactor, RollingSummaryCompactor
from ai.orchestrator.governance.guards import (
    CitationIntegrityGuard,
    DefaultInputGuard,
    GroundednessIntegrityGuard,
    LanguageIntegrityGuard,
)
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.skills import SkillRegistry
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.context_policy import ContextWindowPolicy
from ai.shared.contracts.health import HealthProbe
from ai.shared.contracts.history.session import ContextBudget, ContextCompactor
from ai.shared.contracts.input import InputGuard
from ai.shared.contracts.knowledge import Embedder, KnowledgeStore
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.output import OutputGuard
from ai.shared.contracts.rate_limit import RateLimiter
from ai.shared.contracts.run_control import RunCancellationRegistry, ThreadLeaseStore
from ai.shared.contracts.stream import RunStreamHub
from ai.shared.llm.catalog import resolve_context_window
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.lifecycle import LLMLifecycle
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.persistence.health import build_infrastructure_probes
from ai.shared.persistence.lease import MemoryLeaseStore, create_lease_store
from ai.shared.persistence.memory import StoreSpaceMemory
from ai.shared.persistence.rate_limiter import (
    build_rate_limiter,
    build_user_rate_limiter,
)
from ai.shared.persistence.redis import await_redis
from ai.shared.persistence.run_control import build_run_cancellation
from ai.shared.persistence.stream import create_stream_hub
from ai.shared.persistence.stream_memory import MemoryStreamHub
from ai.shared.resilience.circuit_breaker import CircuitBreakerRegistry
from ai.shared.resilience.concurrency import (
    ConcurrencyGate,
    RunConcurrencyGate,
    build_concurrency_gate,
)
from ai.shared.resilience.mutations import JournalStore, build_journal
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import TokenBudget, create_token_budget

logger = logging.getLogger(__name__)
LifespanFactory = Callable[[FastAPI], AbstractAsyncContextManager[None]]


@dataclass(frozen=True, slots=True)
class AppContainer:
    """Immutable typed container holding all FastAPI lifespan runtime dependencies."""

    settings: Settings
    root_graph: CompiledStateGraph
    stateless_root_graph: CompiledStateGraph
    agent_registry: AgentRegistry
    checkpointer: BaseCheckpointSaver
    memory_store: BaseStore
    knowledge_store: KnowledgeStore
    ingestion_pipeline: IngestionPipeline
    ingestion_job_runner: IngestionJobRunner
    retrieval_engine: RetrievalEngine
    cancel_registry: RunCancellationRegistry
    rate_limiter: RateLimiter
    token_budget: TokenBudget
    llm_metrics: LLMCallMetrics
    stage_metrics: StageExecutionMetrics
    llm_lifecycle: LLMLifecycle
    byok_budget: TokenBudget
    tool_metrics: ToolExecutionMetrics
    classification_metrics: ClassificationMetrics
    circuit_breakers: CircuitBreakerRegistry
    mutation_journal: JournalStore
    shared_http_client: httpx.AsyncClient
    input_guards: tuple[InputGuard, ...]
    output_guards: tuple[OutputGuard, ...]
    health_probes: tuple[HealthProbe, ...]
    redis_client: Redis | None = None
    cache_redis_client: Redis | None = None
    thread_leases: ThreadLeaseStore = field(default_factory=MemoryLeaseStore)
    space_memory: SpaceMemory | None = None
    audit_store: RunAuditStore = field(default_factory=MemoryAuditStore)
    stream_hub: RunStreamHub = field(default_factory=MemoryStreamHub)
    background_tasks: BackgroundTaskTracker = field(default_factory=BackgroundTaskTracker)
    compactor: ContextCompactor = field(default_factory=NullCompactor)
    command_registry: CommandRegistry = field(default_factory=CommandRegistry)
    skill_registry: SkillRegistry = field(default_factory=SkillRegistry)
    user_rate_limiter: RateLimiter | None = None
    concurrency_gate: ConcurrencyGate = field(default_factory=RunConcurrencyGate)


@dataclass(frozen=True)
class RuntimeOverrides:
    """Optional dependency and configuration overrides for application startup."""

    default_llm: ChatRunnable | None = None
    orchestrator_llm: ChatRunnable | None = None
    execution_llm: ChatRunnable | None = None
    registry: AgentRegistry | None = None
    context_policy: ContextWindowPolicy | None = None
    compactor: ContextCompactor | None = None
    input_guards: Sequence[InputGuard] | None = None
    output_guards: Sequence[OutputGuard] | None = None
    max_rounds: int | None = None
    rate_limiter: RateLimiter | None = None
    health_probes: Sequence[HealthProbe] | None = None
    embedder: Embedder | None = None
    knowledge_store: KnowledgeStore | None = None
    memory_store: BaseStore | None = None
    cancel_registry: RunCancellationRegistry | None = None
    thread_leases: ThreadLeaseStore | None = None
    reranker: Reranker | None = None
    parser_registry: ParserRegistry | None = None
    search_registry: SearchProviderRegistry | None = None
    fetch_ladder: UrlFetchLadder | None = None
    library_gateway: LibraryGateway | None = None
    editor_gateway: EditorGateway | None = None
    project_gateway: ProjectGateway | None = None
    experiment_gateway: ExperimentGateway | None = None


async def _run_bounded_warmup_step(
    name: str,
    awaitable: Awaitable[Any],
    *,
    timeout_seconds: float,
) -> None:
    """Run one startup warmup check within `timeout_seconds`, failing open on error."""
    try:
        await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    except (
        RedisError,
        ResponseHandlingException,
        UnexpectedResponse,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        logger.warning("Startup warmup skipped for %s (%s)", name, exc)


async def _run_startup_warmup(
    infra: InfraBundle,
    *,
    timeout_seconds: float = 5.0,
    llm_config: LLMConfig | None = None,
) -> bool:
    """Pre-warm local infrastructure concurrently without paid API calls.

    Redis may be split into state, cache, and stream pools.  Ping each distinct
    pool so the first request does not pay connection setup for a pool that was
    omitted from the old single-client warm-up.
    """
    steps: list[Coroutine[Any, Any, None]] = []
    seen_redis: set[int] = set()
    for name, redis_client in (
        ("redis", infra.redis),
        ("redis_cache", infra.redis_cache),
        ("redis_stream", infra.redis_stream),
    ):
        if redis_client is None or id(redis_client) in seen_redis:
            continue
        seen_redis.add(id(redis_client))
        steps.append(
            _run_bounded_warmup_step(
                name,
                await_redis(redis_client.ping()),
                timeout_seconds=timeout_seconds,
            )
        )
    ensure_ready = getattr(infra.knowledge_store, "ensure_ready", None)
    if callable(ensure_ready):
        result = ensure_ready()
        if inspect.isawaitable(result):
            steps.append(
                _run_bounded_warmup_step(
                    "qdrant_knowledge",
                    result,
                    timeout_seconds=timeout_seconds,
                )
            )
    if steps:
        await asyncio.gather(*steps)

    if llm_config is None:
        return True
    return await _warmup_llm_transport(
        infra.http,
        llm_config,
        timeout_seconds=timeout_seconds,
    )


async def _warmup_llm_transport(
    client: httpx.AsyncClient,
    llm_config: LLMConfig,
    *,
    timeout_seconds: float,
) -> bool:
    """Open the provider transport without paying for a completion request."""
    base_url = str(llm_config.effective_base_url("orchestrator")).strip()
    keys = llm_config.role_api_key_pool("orchestrator")
    api_key = keys[0].get_secret_value().strip() if keys else ""
    if not base_url or not api_key:
        logger.warning("LLM startup warmup skipped: provider URL or credential is not configured")
        return False
    models_url = urljoin(f"{base_url.rstrip('/')}/", "models")
    try:
        response = await asyncio.wait_for(
            client.get(models_url, headers={"Authorization": f"Bearer {api_key}"}),
            timeout=timeout_seconds,
        )
        if response.status_code >= 400:
            logger.warning("LLM startup warmup returned HTTP %s", response.status_code)
            return False
        logger.info("LLM startup warmup completed via provider models endpoint")
        return True
    except (httpx.HTTPError, OSError, TimeoutError) as exc:
        logger.warning("LLM startup warmup failed: %s", exc)
        return False


def build_lifespan(
    settings: Settings,
    *,
    overrides: RuntimeOverrides | None = None,
) -> LifespanFactory:
    """Build the FastAPI lifespan context manager for AI runtime resources."""
    ov = overrides or RuntimeOverrides()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        llm_metrics = LLMCallMetrics()
        stage_metrics = StageExecutionMetrics()
        classification_metrics = ClassificationMetrics()
        llm_lifecycle = LLMLifecycle(settings.llm, llm_metrics)
        if settings.server.app_env != AppEnvironment.TEST:
            llm_lifecycle.mark_warming()
        models = build_models(
            settings,
            default_llm=ov.default_llm,
            orchestrator_llm=ov.orchestrator_llm,
            execution_llm=ov.execution_llm,
            llm_metrics=llm_metrics,
        )
        input_guards: tuple[InputGuard, ...] = (
            tuple(ov.input_guards) if ov.input_guards is not None else (DefaultInputGuard(),)
        )
        output_guards: tuple[OutputGuard, ...] = (
            tuple(ov.output_guards)
            if ov.output_guards is not None
            else (CitationIntegrityGuard(), GroundednessIntegrityGuard(), LanguageIntegrityGuard())
        )

        async with AsyncExitStack() as stack:
            stack.callback(llm_lifecycle.close)
            seen_models: set[int] = set()
            for m in (models.default, models.orchestrator, models.execution):
                if isinstance(m, ContextAwareChatRunnable) and id(m) not in seen_models:
                    seen_models.add(id(m))
                    stack.push_async_callback(m.aclose)
            infra = await enter_infra(
                stack,
                settings,
                memory_store=ov.memory_store,
                knowledge_store=ov.knowledge_store,
                embedder=ov.embedder,
            )
            command_registry = CommandRegistry()
            skill_registry = SkillRegistry()
            space_memory = StoreSpaceMemory(infra.memory_store)
            context_budget = ContextBudget.for_context_window(
                resolve_context_window(settings.llm.model)
            )
            background_tasks = BackgroundTaskTracker()
            agents = build_agents(
                settings,
                infra,
                models,
                parser_registry=ov.parser_registry,
                reranker=ov.reranker,
                search_registry=ov.search_registry,
                fetch_ladder=ov.fetch_ladder,
                library_gateway=ov.library_gateway,
                editor_gateway=ov.editor_gateway,
                project_gateway=ov.project_gateway,
                experiment_gateway=ov.experiment_gateway,
                skill_registry=skill_registry,
                space_memory=space_memory,
                context_budget=context_budget,
                task_tracker=background_tasks,
            )
            stack.push_async_callback(agents.rag_module.aclose)
            active_registry = (
                ov.registry if ov.registry is not None else AgentRegistry(agents.definitions)
            )
            external_ingest_queue = None
            if settings.ingestion.worker_mode == "worker" and infra.redis is not None:
                external_ingest_queue = RedisIngestionQueue(
                    infra.redis,
                    stream_key=settings.ingestion.queue_stream_key,
                    group_name=settings.ingestion.queue_group_name,
                    max_queue_size=settings.ingestion.max_queue_size,
                    dead_letter_stream_key=settings.ingestion.queue_dead_letter_stream_key,
                )
            ingestion_job_runner = IngestionJobRunner(
                agents.ingestion_pipeline,
                build_ingestion_job_store(
                    infra.redis,
                    ttl_seconds=settings.ingestion.job_ttl_seconds,
                ),
                max_concurrency=settings.ingestion.max_concurrency,
                max_queue_size=settings.ingestion.max_queue_size,
                external_queue=external_ingest_queue,
                spool_dir=settings.ingestion.spool_dir,
                write_behind=settings.ingestion.lazy_write_behind,
                task_tracker=background_tasks,
            )
            stack.push_async_callback(ingestion_job_runner.aclose)

            cancel_registry = (
                ov.cancel_registry
                if ov.cancel_registry is not None
                else build_run_cancellation(infra.redis)
            )
            thread_leases = (
                ov.thread_leases
                if ov.thread_leases is not None
                else create_lease_store(infra.redis)
            )
            rate_limiter = (
                ov.rate_limiter
                if ov.rate_limiter is not None
                else build_rate_limiter(settings.rate_limit, infra.redis)
            )
            user_rate_limiter = (
                None
                if ov.rate_limiter is not None
                else build_user_rate_limiter(settings.rate_limit, infra.redis)
            )
            concurrency_gate = build_concurrency_gate(
                infra.redis,
                max_global=settings.server.max_concurrent_runs,
                max_per_space=settings.server.max_concurrent_runs_per_space,
            )
            health_probes: tuple[HealthProbe, ...] = (
                tuple(ov.health_probes)
                if ov.health_probes is not None
                else build_infrastructure_probes(
                    settings.database,
                    infra.checkpointer,
                    infra.redis,
                    infra.qdrant,
                    redis_cache_client=infra.redis_cache,
                    llm_config=settings.llm,
                )
            )

            active_context_policy: ContextWindowPolicy = (
                ov.context_policy
                if ov.context_policy is not None
                else SlidingWindowContextPolicy.from_budget(context_budget)
            )

            def _build_graph(
                active_cp: BaseCheckpointSaver | None,
                *,
                compactor: ContextCompactor,
            ) -> CompiledStateGraph:
                return build_root_graph(
                    default_llm=models.default,
                    orchestrator_llm=models.orchestrator,
                    execution_llm=models.execution,
                    registry=active_registry,
                    context_policy=active_context_policy,
                    compactor=compactor,
                    output_guards=output_guards,
                    max_rounds=(
                        ov.max_rounds
                        if ov.max_rounds is not None
                        else settings.orchestrator.max_rounds
                    ),
                    checkpointer=active_cp,
                    store=infra.memory_store,
                    space_memory=space_memory,
                    skill_registry=skill_registry,
                    classification_metrics=classification_metrics,
                    # Test/local runs use deterministic admission so scripted
                    # supervisor models are not consumed by hidden classifier
                    # or context-planner calls. Production keeps both semantic
                    # stages enabled.
                    enable_semantic_classification=settings.server.app_env != AppEnvironment.TEST,
                    enable_semantic_context_planning=settings.server.app_env != AppEnvironment.TEST,
                    stage_metrics=stage_metrics,
                )

            session_compactor: ContextCompactor = (
                ov.compactor
                if ov.compactor is not None
                else RollingSummaryCompactor.from_budget(models.orchestrator, context_budget)
            )
            app.state.container = AppContainer(
                settings=settings,
                root_graph=_build_graph(infra.checkpointer, compactor=session_compactor),
                stateless_root_graph=_build_graph(None, compactor=NullCompactor()),
                agent_registry=active_registry,
                checkpointer=infra.checkpointer,
                memory_store=infra.memory_store,
                knowledge_store=infra.knowledge_store,
                ingestion_pipeline=agents.ingestion_pipeline,
                ingestion_job_runner=ingestion_job_runner,
                retrieval_engine=agents.retrieval_engine,
                cancel_registry=cancel_registry,
                rate_limiter=rate_limiter,
                token_budget=create_token_budget(infra.redis, config=settings.token_budget),
                llm_metrics=llm_metrics,
                stage_metrics=stage_metrics,
                llm_lifecycle=llm_lifecycle,
                byok_budget=create_token_budget(infra.redis, config=settings.byok_budget),
                tool_metrics=ToolExecutionMetrics(),
                classification_metrics=classification_metrics,
                circuit_breakers=agents.circuit_breakers,
                mutation_journal=build_journal(infra.redis),
                shared_http_client=infra.http,
                input_guards=input_guards,
                output_guards=output_guards,
                health_probes=health_probes,
                redis_client=infra.redis,
                cache_redis_client=infra.redis_cache or infra.redis,
                thread_leases=thread_leases,
                space_memory=space_memory,
                audit_store=create_audit_store(infra.redis),
                # Tests and local isolated runs must not depend on an incidental
                # Redis process. Production keeps the distributed stream hub.
                stream_hub=create_stream_hub(
                    None
                    if settings.server.app_env == AppEnvironment.TEST
                    else (infra.redis_stream or infra.redis_cache or infra.redis)
                ),
                compactor=session_compactor,
                command_registry=command_registry,
                skill_registry=skill_registry,
                background_tasks=background_tasks,
                user_rate_limiter=user_rate_limiter,
                concurrency_gate=concurrency_gate,
            )
            if settings.server.app_env != AppEnvironment.TEST:
                warmup_ok = await _run_startup_warmup(infra, llm_config=settings.llm)
                if warmup_ok:
                    llm_lifecycle.mark_ready()
                else:
                    llm_lifecycle.mark_degraded()
            try:
                yield
            finally:
                drain_timeout = 0.0 if settings.server.app_env == AppEnvironment.TEST else 25.0
                await app.state.container.background_tasks.shutdown(
                    drain_timeout_seconds=drain_timeout
                )

    return lifespan
