"""Assembled `rag_agent` vertical-slice module."""

from dataclasses import dataclass

import httpx

from ai.agents.rag.cache.service import RagResponseCache
from ai.agents.rag.capabilities.ingestion.chunker import MarkdownStructureChunker
from ai.agents.rag.capabilities.ingestion.file_fetcher import (
    FileContentFetcher,
    HttpFileContentFetcher,
)
from ai.agents.rag.capabilities.ingestion.lazy_indexer import LazyPdfIndexer
from ai.agents.rag.capabilities.ingestion.parsers import (
    ParserRegistry,
    build_default_parser_registry,
)
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.retrieval.contracts import Reranker
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.hot_cache import SourceChunkCache
from ai.agents.rag.capabilities.retrieval.reranker import build_reranker
from ai.agents.rag.entrypoint import build_rag_agent_definition
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.shared.config.rag import IngestionConfig, RagConfig, RerankConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.knowledge import KnowledgeStore
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile
from ai.shared.resilience.task_tracker import BackgroundTaskTracker


@dataclass(frozen=True)
class RagModule:
    """Assembled RAG dependencies exposed cleanly for Composition Root wiring."""

    parser_registry: ParserRegistry
    chunker: MarkdownStructureChunker
    ingestion_pipeline: IngestionPipeline
    reranker: Reranker
    retrieval_engine: RetrievalEngine
    agent_definition: AgentDefinition
    lazy_indexer: LazyPdfIndexer | None = None

    async def aclose(self) -> None:
        """Drain agent-owned lazy-index write-behind work during shutdown."""
        if self.lazy_indexer is not None:
            await self.lazy_indexer.drain_write_behind(timeout_seconds=5.0)


def build_rag_module(
    *,
    llm: ChatRunnable,
    knowledge_store: KnowledgeStore,
    ingestion_config: IngestionConfig | None = None,
    rerank_config: RerankConfig | None = None,
    rag_config: RagConfig | None = None,
    agent_config: RagAgentConfig | None = None,
    parser_registry: ParserRegistry | None = None,
    chunker: MarkdownStructureChunker | None = None,
    reranker: Reranker | None = None,
    allow_remote_rerank: bool = True,
    embedding_base_url: str = "",
    embedding_api_key: str = "",
    backend_url: str = "",
    internal_api_key: str = "",
    file_fetcher: FileContentFetcher | None = None,
    lazy_indexer: LazyPdfIndexer | None = None,
    http_client: httpx.AsyncClient | None = None,
    redis_client: object | None = None,
    lock_redis_client: object | None = None,
    source_chunk_cache: SourceChunkCache | None = None,
    task_tracker: BackgroundTaskTracker | None = None,
) -> RagModule:
    """Assemble the ingestion pipeline, retrieval engine, and `rag_agent` definition."""
    ing_cfg = ingestion_config or IngestionConfig()
    rnk_cfg = rerank_config or RerankConfig()
    profile = resolve_adaptive_resource_profile()

    active_parsers = parser_registry or build_default_parser_registry()
    active_chunker = chunker or MarkdownStructureChunker(
        chunk_size_tokens=ing_cfg.chunk_size_tokens,
        chunk_overlap_tokens=ing_cfg.chunk_overlap_tokens,
    )
    active_cache = (
        RagResponseCache(
            redis_client,
            ttl_seconds=rag_config.response_cache_ttl_seconds if rag_config else 300,
            key_prefix=rag_config.response_cache_key_prefix if rag_config else "ai:rag:resp",
        )
        if redis_client is not None and (rag_config is None or rag_config.response_cache_enabled)
        else None
    )
    active_hot_cache = source_chunk_cache or SourceChunkCache(
        redis_client,
        l1_max_bytes=profile.l1_doc_cache_max_bytes,
        l1_max_docs=profile.l1_doc_cache_max_docs,
    )
    pipeline = IngestionPipeline(
        parser_registry=active_parsers,
        chunker=active_chunker,
        knowledge_store=knowledge_store,
        max_file_bytes=ing_cfg.max_file_bytes,
        max_pages=ing_cfg.max_pages,
        on_space_mutated=active_cache.invalidate_space if active_cache is not None else None,
        source_chunk_cache=active_hot_cache,
    )
    active_reranker = reranker or build_reranker(
        rnk_cfg,
        allow_remote=allow_remote_rerank,
        http_client=http_client,
        embedding_base_url=embedding_base_url,
        embedding_api_key=embedding_api_key,
    )
    retrieval_engine = RetrievalEngine(
        knowledge_store=knowledge_store,
        reranker=active_reranker,
        candidate_pool_size=rnk_cfg.candidate_pool_size,
        default_top_k=rnk_cfg.top_k,
        min_chunks_per_scoped_doc=rnk_cfg.min_chunks_per_scoped_doc,
        max_multi_doc_top_k=rnk_cfg.max_multi_doc_top_k,
        full_context_max_tokens=rnk_cfg.full_context_max_tokens,
        neighbor_window=rnk_cfg.neighbor_window,
        neighbor_max_anchors=rnk_cfg.neighbor_max_anchors,
        neighbor_max_tokens=rnk_cfg.neighbor_max_tokens,
        self_route_max_tokens=rnk_cfg.self_route_max_tokens,
        search_timeout_seconds=rnk_cfg.search_timeout_seconds,
        redis_client=redis_client,
        source_chunk_cache=active_hot_cache,
    )
    active_lazy_indexer = lazy_indexer
    if active_lazy_indexer is None and (file_fetcher is not None or backend_url.strip()):
        active_fetcher = file_fetcher or HttpFileContentFetcher(
            backend_url=backend_url,
            timeout_seconds=ing_cfg.file_fetch_timeout_seconds,
            max_bytes=ing_cfg.max_file_bytes,
            http_client=http_client,
            internal_api_key=internal_api_key,
        )
        active_lazy_indexer = LazyPdfIndexer(
            ingestion_pipeline=pipeline,
            knowledge_store=knowledge_store,
            file_fetcher=active_fetcher,
            max_per_turn=ing_cfg.lazy_max_per_turn,
            per_file_timeout_seconds=ing_cfg.lazy_per_file_timeout_seconds,
            redis_client=lock_redis_client or redis_client,
            source_chunk_cache=active_hot_cache,
            write_behind=ing_cfg.lazy_write_behind,
            write_behind_concurrency=profile.write_behind_concurrency,
            task_tracker=task_tracker,
        )
    resolved_agent_cfg = (
        agent_config
        if agent_config is not None
        else (
            RagAgentConfig.model_validate(rag_config.model_dump())
            if rag_config is not None
            else None
        )
    )
    agent_definition = build_rag_agent_definition(
        llm,
        retrieval_engine,
        config=resolved_agent_cfg,
        lazy_indexer=active_lazy_indexer,
        response_cache=active_cache,
    )
    return RagModule(
        parser_registry=active_parsers,
        chunker=active_chunker,
        ingestion_pipeline=pipeline,
        reranker=active_reranker,
        retrieval_engine=retrieval_engine,
        agent_definition=agent_definition,
        lazy_indexer=active_lazy_indexer,
    )


__all__ = ["RagModule", "build_rag_module"]
