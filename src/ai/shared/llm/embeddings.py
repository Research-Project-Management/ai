"""Embedding adapters: OpenAI-compatible remote/local embedder, fallback chain, and hash stub."""

import asyncio
import hashlib
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Sequence

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.knowledge import Embedder
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.resilience.contracts import CircuitBreakerConfig, CircuitOpenError
from ai.shared.resilience.tool_runner import execute_tool_safely

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"\w+")
_QUERY_CACHE_CAPACITY = 256

def _can_failover_embedder(exc: Exception) -> bool:
    """Allow transient provider errors and local-provider runtime outages only."""
    if isinstance(exc, CircuitOpenError):
        return True
    if classify_upstream_failure(exc).retryable:
        return True
    # Local TEI/Ollama adapters commonly surface overload as RuntimeError without status.
    return isinstance(exc, RuntimeError) and not isinstance(
        getattr(exc, "status_code", None), int
    )


class DeterministicHashEmbedder:
    """Offline L2-normalized token hash embedder for tests and local dev without API keys."""

    def __init__(self, *, dimensions: int = 1024) -> None:
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little")
            idx = (raw_int >> 1) % self._dimensions
            sign = 1.0 if (raw_int & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class OpenAICompatibleEmbedder:
    """Async dense embedder backed by an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimensions: int,
        base_url: str = "",
        timeout: float = 30.0,
        max_retries: int = 2,
        batch_size: int = 16,
        max_concurrency: int = 1,
        max_input_chars: int = 0,
        send_dimensions: bool = False,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._dimensions = dimensions
        self._max_input_chars = max_input_chars
        self._timeout = timeout
        self._request_semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._circuit_breaker = circuit_breaker
        self._client = OpenAIEmbeddings(
            model=model,
            dimensions=dimensions if send_dimensions else None,
            api_key=SecretStr(api_key or "local"),
            base_url=base_url or None,
            timeout=timeout,
            max_retries=max_retries,
            chunk_size=batch_size,
            check_embedding_ctx_length=False,
        )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _prepare_text(self, text: str) -> str:
        if self._max_input_chars > 0:
            return text[: self._max_input_chars]
        return text

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = [self._prepare_text(t) for t in texts]
        async with self._request_semaphore:
            return await execute_tool_safely(
                self._client.aembed_documents,
                prepared,
                timeout_seconds=self._timeout,
                total_timeout_seconds=self._timeout,
                max_retries=0,
                circuit_breaker=self._circuit_breaker,
                tool_name="embedding_documents",
            )

    async def embed_query(self, text: str) -> list[float]:
        prepared = self._prepare_text(text)
        cached = self._query_cache.get(prepared)
        if cached is not None:
            self._query_cache.move_to_end(prepared)
            return list(cached)
        async with self._request_semaphore:
            vec = await execute_tool_safely(
                self._client.aembed_query,
                prepared,
                timeout_seconds=self._timeout,
                total_timeout_seconds=self._timeout,
                max_retries=0,
                circuit_breaker=self._circuit_breaker,
                tool_name="embedding_query",
            )
        self._query_cache[prepared] = vec
        if len(self._query_cache) > _QUERY_CACHE_CAPACITY:
            self._query_cache.popitem(last=False)
        return list(vec)


class FallbackEmbedder:
    """Same-dimension primary -> fallback embedder (e.g. local TEI/Ollama -> cloud API)."""

    def __init__(self, primary: Embedder, fallback: Embedder) -> None:
        if primary.dimensions != fallback.dimensions:
            raise ValueError(
                f"Primary ({primary.dimensions}d) and fallback ({fallback.dimensions}d) "
                "embedders must match dimensions"
            )
        self._primary = primary
        self._fallback = fallback

    @property
    def dimensions(self) -> int:
        return self._primary.dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return await self._primary.embed_documents(texts)
        except Exception as exc:
            if not _can_failover_embedder(exc):
                raise
            logger.warning("Primary embedder batch failed (%s); switching to fallback", exc)
            return await self._fallback.embed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        try:
            return await self._primary.embed_query(text)
        except Exception as exc:
            if not _can_failover_embedder(exc):
                raise
            logger.warning("Primary embedder query failed (%s); switching to fallback", exc)
            return await self._fallback.embed_query(text)


def build_embedder(
    embedding_cfg: EmbeddingConfig,
    llm_cfg: LLMConfig,
    *,
    allow_remote: bool = True,
) -> Embedder:
    """Build remote/local OpenAI-compatible embedder, optional fallback, or local hash stub."""
    explicit_base = embedding_cfg.base_url.strip()
    primary_key = embedding_cfg.effective_api_key(llm_cfg)
    if not allow_remote or embedding_cfg.provider == "local_hash":
        return DeterministicHashEmbedder(dimensions=embedding_cfg.dimensions)
    if not explicit_base and not primary_key:
        if embedding_cfg.provider == "openai":
            raise ValueError(
                "EMBEDDING_PROVIDER=openai requires an embedding/LLM API key "
                "or an explicit EMBEDDING_BASE_URL"
            )
        return DeterministicHashEmbedder(dimensions=embedding_cfg.dimensions)

    effective_base = embedding_cfg.effective_base_url(llm_cfg)
    primary = OpenAICompatibleEmbedder(
        api_key=primary_key or "local",
        model=embedding_cfg.model,
        dimensions=embedding_cfg.dimensions,
        base_url=effective_base,
        timeout=embedding_cfg.timeout_seconds,
        max_retries=embedding_cfg.max_retries,
        batch_size=embedding_cfg.batch_size,
        max_concurrency=embedding_cfg.max_concurrency,
        max_input_chars=embedding_cfg.max_input_chars,
        send_dimensions=embedding_cfg.should_send_dimensions(),
        circuit_breaker=CircuitBreaker(
            "embedding.primary",
            CircuitBreakerConfig(
                failure_threshold=embedding_cfg.circuit_failure_threshold,
                recovery_timeout_seconds=embedding_cfg.circuit_recovery_seconds,
                half_open_max_calls=embedding_cfg.circuit_half_open_max_calls,
            ),
        ),
    )

    if embedding_cfg.has_fallback:
        fb_base = embedding_cfg.fallback_base_url.strip() or effective_base
        fb_key = embedding_cfg.fallback_api_key.get_secret_value().strip() or (
            "local" if embedding_cfg.fallback_base_url.strip() else primary_key
        )
        fb_model = embedding_cfg.effective_fallback_model
        secondary = OpenAICompatibleEmbedder(
            api_key=fb_key,
            model=fb_model,
            dimensions=embedding_cfg.dimensions,
            base_url=fb_base,
            timeout=embedding_cfg.timeout_seconds,
            max_retries=embedding_cfg.fallback_max_retries,
            batch_size=embedding_cfg.batch_size,
            max_concurrency=embedding_cfg.max_concurrency,
            max_input_chars=embedding_cfg.max_input_chars,
            send_dimensions=embedding_cfg.should_send_dimensions(fb_model),
            circuit_breaker=CircuitBreaker(
                "embedding.fallback",
                CircuitBreakerConfig(
                    failure_threshold=embedding_cfg.circuit_failure_threshold,
                    recovery_timeout_seconds=embedding_cfg.circuit_recovery_seconds,
                    half_open_max_calls=embedding_cfg.circuit_half_open_max_calls,
                ),
            ),
        )
        return FallbackEmbedder(primary=primary, fallback=secondary)

    return primary
