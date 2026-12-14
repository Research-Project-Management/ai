"""Runtime builders for models, infrastructure clients, and specialist agents."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from ai.agents.editor.adapters.gateway.contracts import EditorGateway
from ai.agents.editor.adapters.github.client import HttpGitHubArtifactClient
from ai.agents.editor.module import build_editor_module
from ai.agents.experiment.domain.ports import ExperimentGateway
from ai.agents.experiment.module import build_experiment_module
from ai.agents.library.adapters.gateway.contracts import LibraryGateway
from ai.agents.library.module import build_library_module
from ai.agents.project.adapters.gateway.contracts import ProjectGateway
from ai.agents.project.module import build_project_module
from ai.agents.rag.capabilities.ingestion.parsers import ParserRegistry
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.retrieval.contracts import Reranker
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.module import RagModule, build_rag_module
from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.module import build_web_search_module
from ai.shared.config.server import AppEnvironment
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.knowledge import Embedder, KnowledgeStore
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.session import ContextBudget
from ai.shared.extensions.mcp import McpSpaceRegistry
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.catalog import resolve_context_window
from ai.shared.llm.factory import ChatRunnable, build_chat_model
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.persistence.checkpointer import create_checkpointer, create_postgres_pool
from ai.shared.persistence.knowledge import create_knowledge_store
from ai.shared.persistence.memory import StoreSpaceMemory
from ai.shared.persistence.qdrant import create_qdrant_client
from ai.shared.persistence.redis import create_redis_client
from ai.shared.persistence.spill import create_spill_store
from ai.shared.persistence.store import create_memory_store
from ai.shared.resilience.cache import create_tool_cache
from ai.shared.resilience.circuit_breaker import CircuitBreakerRegistry
from ai.shared.resilience.metrics import LLMCallMetrics
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.workflow.spill import SpillConfig, spill_hook
from ai.shared.workflow.tools import (
    load_skill_tool,
    read_spill_tool,
    remember_preference_tool,
    space_mcp_tools,
    todo_write_tool,
)


@dataclass(frozen=True)
class ModelBundle:
    """Chat runnables resolved by canonical platform role."""

    response: ChatRunnable
    control: ChatRunnable
    specialist: ChatRunnable
    utility: ChatRunnable | None = None


@dataclass(frozen=True)
class InfraBundle:
    """Managed async IO clients and backing persistence stores for one lifespan."""

    http: httpx.AsyncClient
    checkpointer: BaseCheckpointSaver
    redis: Redis | None
    qdrant: AsyncQdrantClient | None
    memory_store: BaseStore
    knowledge_store: KnowledgeStore
    redis_stream: Redis | None = None
    redis_cache: Redis | None = None


@dataclass(frozen=True)
class AgentBundle:
    """Assembled specialist agent definitions plus exposed RAG services."""

    definitions: list[AgentDefinition]
    ingestion_pipeline: IngestionPipeline
    retrieval_engine: RetrievalEngine
    circuit_breakers: CircuitBreakerRegistry
    rag_module: RagModule


def build_models(
    settings: Settings,
    *,
    llm: ChatRunnable | None = None,
    utility_llm: ChatRunnable | None = None,
    control_llm: ChatRunnable | None = None,
    llm_metrics: LLMCallMetrics | None = None,
    temperature: float | None = None,
) -> ModelBundle:
    """Construct response, utility, control, and specialist chat runnables."""
    response_llm: ChatRunnable = llm or ContextAwareChatRunnable(
        build_chat_model(settings.llm, role="response", temperature=temperature),
        config=settings.llm,
        role="response",
        metrics=llm_metrics,
    )
    utility_override = utility_llm or llm
    active_utility: ChatRunnable = (
        utility_override
        if utility_override is not None
        else ContextAwareChatRunnable(
            build_chat_model(settings.llm, role="utility", temperature=temperature),
            config=settings.llm,
            role="utility",
            metrics=llm_metrics,
        )
    )
    control_override = control_llm or llm
    active_control: ChatRunnable = (
        control_override
        if control_override is not None
        else ContextAwareChatRunnable(
            build_chat_model(settings.llm, role="control", temperature=temperature),
            config=settings.llm,
            role="control",
            metrics=llm_metrics,
        )
    )
    specialist_llm: ChatRunnable = llm or ContextAwareChatRunnable(
        build_chat_model(settings.llm, role="specialist", temperature=temperature),
        config=settings.llm,
        role="specialist",
        metrics=llm_metrics,
    )
    return ModelBundle(
        response=response_llm,
        utility=active_utility,
        control=active_control,
        specialist=specialist_llm,
    )


async def enter_infra(
    stack: AsyncExitStack,
    settings: Settings,
    *,
    memory_store: BaseStore | None = None,
    knowledge_store: KnowledgeStore | None = None,
    embedder: Embedder | None = None,
) -> InfraBundle:
    """Enter all async infrastructure context managers onto the shared exit stack."""
    http = await stack.enter_async_context(
        httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=settings.server.http_max_connections,
                max_keepalive_connections=settings.server.http_max_keepalive_connections,
                keepalive_expiry=settings.server.http_keepalive_expiry_seconds,
            ),
            timeout=settings.server.http_timeout_seconds,
        )
    )
    pg_pool = await stack.enter_async_context(create_postgres_pool(settings.database.postgres))
    checkpointer = await stack.enter_async_context(
        create_checkpointer(settings.database.postgres, pool=pg_pool)
    )
    redis = await stack.enter_async_context(create_redis_client(settings.database.redis))
    cache_url = settings.database.redis.effective_cache_url
    state_url = settings.database.redis.redis_url.get_secret_value().strip()
    redis_cache = (
        redis
        if cache_url == state_url
        else await stack.enter_async_context(
            create_redis_client(settings.database.redis, url_override=cache_url)
        )
    )
    redis_stream = await stack.enter_async_context(
        create_redis_client(
            settings.database.redis,
            url_override=cache_url,
            max_connections=settings.database.redis.redis_stream_max_connections,
        )
    )
    qdrant = await stack.enter_async_context(create_qdrant_client(settings.database.qdrant))
    active_memory = (
        memory_store
        if memory_store is not None
        else await stack.enter_async_context(
            create_memory_store(settings.database.postgres, pool=pg_pool)
        )
    )
    active_knowledge = (
        knowledge_store
        if knowledge_store is not None
        else await stack.enter_async_context(
            create_knowledge_store(
                settings.embedding,
                settings.llm,
                qdrant,
                embedder=embedder,
                allow_remote_embeddings=(settings.server.app_env != AppEnvironment.TEST),
            )
        )
    )
    return InfraBundle(
        http=http,
        checkpointer=checkpointer,
        redis=redis,
        redis_cache=redis_cache,
        redis_stream=redis_stream,
        qdrant=qdrant,
        memory_store=active_memory,
        knowledge_store=active_knowledge,
    )


def build_agents(
    settings: Settings,
    infra: InfraBundle,
    models: ModelBundle,
    *,
    parser_registry: ParserRegistry | None = None,
    reranker: Reranker | None = None,
    search_registry: SearchProviderRegistry | None = None,
    fetch_ladder: UrlFetchLadder | None = None,
    library_gateway: LibraryGateway | None = None,
    editor_gateway: EditorGateway | None = None,
    project_gateway: ProjectGateway | None = None,
    experiment_gateway: ExperimentGateway | None = None,
    skill_registry: SkillRegistry | None = None,
    mcp_registry: McpSpaceRegistry | None = None,
    space_memory: SpaceMemory | None = None,
    context_budget: ContextBudget | None = None,
    task_tracker: BackgroundTaskTracker | None = None,
) -> AgentBundle:
    """Assemble all enabled specialist agent modules and shared services."""
    allow_remote = settings.server.app_env != AppEnvironment.TEST
    internal_key = settings.server.internal_api_key.get_secret_value().strip()
    backend_url = settings.server.backend_url

    cache_redis = infra.redis_cache or infra.redis
    rag = build_rag_module(
        llm=models.specialist,
        knowledge_store=infra.knowledge_store,
        ingestion_config=settings.ingestion,
        rerank_config=settings.rerank,
        rag_config=settings.rag,
        parser_registry=parser_registry,
        reranker=reranker,
        allow_remote_rerank=allow_remote,
        embedding_base_url=settings.embedding.effective_base_url(settings.llm),
        embedding_api_key=settings.embedding.effective_api_key(settings.llm),
        backend_url=backend_url,
        internal_api_key=internal_key,
        http_client=infra.http,
        redis_client=cache_redis,
        lock_redis_client=infra.redis,
        task_tracker=task_tracker,
    )
    web_search = build_web_search_module(
        llm=models.specialist,
        config=settings.web_search,
        redis_client=cache_redis,
        search_registry=search_registry,
        fetch_ladder=fetch_ladder,
        http_client=infra.http,
        allow_remote=allow_remote,
    )
    tool_cache = create_tool_cache(cache_redis)
    spill_store = create_spill_store(cache_redis)
    active_memory = space_memory or StoreSpaceMemory(infra.memory_store)
    active_budget = context_budget or ContextBudget.for_context_window(
        resolve_context_window(settings.llm.model)
    )
    tool_hooks = (spill_hook(spill_store, config=SpillConfig.from_budget(active_budget)),)
    active_skills = skill_registry or SkillRegistry()
    mcp_shared = (
        space_mcp_tools(mcp_registry, http_client=infra.http)
        if mcp_registry is not None
        else ()
    )
    shared_tools = (
        read_spill_tool(spill_store),
        remember_preference_tool(active_memory),
        todo_write_tool(),
        load_skill_tool(active_skills),
        *mcp_shared,
    )
    circuit_breakers = CircuitBreakerRegistry()
    github_client = HttpGitHubArtifactClient(
        http_client=infra.http,
        circuit_breaker=circuit_breakers.get_or_create("github"),
        cache=tool_cache,
    )

    definitions: list[AgentDefinition] = [rag.agent_definition, web_search.agent_definition]
    if settings.library.enabled:
        library = build_library_module(
            llm=models.specialist,
            config=settings.library,
            gateway=library_gateway,
            http_client=infra.http,
            backend_url=backend_url,
            internal_api_key=internal_key,
            circuit_breaker=circuit_breakers.get_or_create("backend:library"),
            hooks=tool_hooks,
            shared_tools=shared_tools,
        )
        definitions.append(library.agent_definition)
    if settings.editor.enabled:
        editor = build_editor_module(
            llm=models.specialist,
            config=settings.editor,
            gateway=editor_gateway,
            http_client=infra.http,
            backend_url=backend_url,
            internal_api_key=internal_key,
            circuit_breaker=circuit_breakers.get_or_create("backend:pages"),
            artifact_client=github_client,
            hooks=tool_hooks,
            shared_tools=shared_tools,
        )
        definitions.append(editor.agent_definition)
    if settings.project.enabled:
        project = build_project_module(
            llm=models.specialist,
            config=settings.project,
            gateway=project_gateway,
            http_client=infra.http,
            backend_url=backend_url,
            internal_api_key=internal_key,
            circuit_breaker=circuit_breakers.get_or_create("backend:project"),
            hooks=tool_hooks,
            shared_tools=shared_tools,
        )
        definitions.append(project.agent_definition)
    if settings.experiment.enabled:
        experiment = build_experiment_module(
            llm=models.specialist,
            config=settings.experiment,
            gateway=experiment_gateway,
            http_client=infra.http,
            backend_url=backend_url,
            internal_api_key=internal_key,
            circuit_breaker=circuit_breakers.get_or_create("backend:experiments"),
            hooks=tool_hooks,
            shared_tools=shared_tools,
        )
        definitions.append(experiment.agent_definition)

    return AgentBundle(
        definitions=definitions,
        ingestion_pipeline=rag.ingestion_pipeline,
        retrieval_engine=rag.retrieval_engine,
        circuit_breakers=circuit_breakers,
        rag_module=rag,
    )
