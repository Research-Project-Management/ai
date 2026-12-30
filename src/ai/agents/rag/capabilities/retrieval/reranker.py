"""Reranker adapters with remote-to-local fallback."""

import itertools
import logging
import re
import time
from collections.abc import Sequence
from typing import Final

import httpx

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, Reranker
from ai.shared.config.rag import RerankConfig
from ai.shared.contracts.knowledge import KnowledgeHit

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"\w+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "much",
        "of",
        "on",
        "or",
        "summarize",
        "summary",
        "explain",
        "describe",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "là",
        "và",
        "của",
        "trong",
        "cho",
        "các",
        "những",
        "một",
        "như",
        "thế",
        "nào",
        "tóm",
        "tắt",
    }
)
_REF_QUERY_RE = re.compile(
    r"\b(references?|bibliography|citations?|cited\s+works?)\b|tài\s+liệu\s+tham\s+khảo|trích\s+dẫn",
    re.IGNORECASE,
)
_REF_SECTION_RE = re.compile(
    r"(?:^|>|\s)(?:references?|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)
_REF_ENTRY_RE = re.compile(r"(?:^|\n)\s*\[\d+\]\s+[A-Z]")
_CONTEXTUAL_HEADER_RE = re.compile(r"^\[(?:Document|Section):[^\n]*\]\n")

_RANK_PRIOR_DECAY: Final[float] = 0.20
_PRIOR_WEIGHT_WITH_MATCH: Final[float] = 0.22
_PRIOR_WEIGHT_NO_MATCH: Final[float] = 0.08
_TOKEN_RECALL_WEIGHT: Final[float] = 0.48
_BIGRAM_SCORE_WEIGHT: Final[float] = 0.14
_SECTION_OVERLAP_WEIGHT: Final[float] = 0.12
_TITLE_OVERLAP_WEIGHT: Final[float] = 0.04
_BIBLIOGRAPHY_PENALTY_FACTOR: Final[float] = 0.45


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(tokens: Sequence[str]) -> set[str]:
    filtered = {t for t in tokens if t not in _STOPWORDS and len(t) > 1}
    return filtered if filtered else set(tokens)


def _strip_contextual_header(content: str) -> str:
    return _CONTEXTUAL_HEADER_RE.sub("", content, count=1)


def _is_bibliography_chunk(hit: KnowledgeHit, *, body: str | None = None) -> bool:
    section = str(hit.metadata.get("section") or "")
    text = _strip_contextual_header(hit.content) if body is None else body
    return bool(_REF_SECTION_RE.search(section)) or len(_REF_ENTRY_RE.findall(text)) >= 3


class LexicalHybridReranker:
    """Fast local zero-network reranker blending lexical content recall, section match, and RRF prior."""

    @property
    def prefers_expanded_query(self) -> bool:
        """Lexical scoring benefits from expanded multi-query terms."""
        return True

    async def rerank(
        self,
        query: str,
        candidates: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[RankedPassage]:
        if not candidates or top_k <= 0:
            return []

        wants_refs = bool(_REF_QUERY_RE.search(query))
        q_tokens = _tokenize(query)
        q_set = _content_tokens(q_tokens)
        q_bigrams = set(itertools.pairwise(q_tokens))

        scored: list[RankedPassage] = []
        for idx, hit in enumerate(candidates):
            rank_prior = 1.0 / (1.0 + idx * _RANK_PRIOR_DECAY)
            body_text = _strip_contextual_header(hit.content)
            body_tokens = _tokenize(body_text)
            body_set = set(body_tokens)
            section_set = _content_tokens(_tokenize(str(hit.metadata.get("section", ""))))
            title_set = _content_tokens(_tokenize(hit.title))

            if q_set:
                token_recall = len(q_set & body_set) / len(q_set)
                section_overlap = len(q_set & section_set) / len(q_set)
                title_overlap = len(q_set & title_set) / len(q_set)
            else:
                token_recall = 0.0
                section_overlap = 0.0
                title_overlap = 0.0

            if q_bigrams:
                body_bigrams = set(itertools.pairwise(body_tokens))
                bigram_score = len(q_bigrams & body_bigrams) / len(q_bigrams)
            else:
                bigram_score = 0.0

            has_lexical_match = (
                token_recall > 0.0
                or bigram_score > 0.0
                or section_overlap > 0.0
                or title_overlap > 0.0
            )
            prior_weight = (
                _PRIOR_WEIGHT_WITH_MATCH
                if (has_lexical_match or not q_set)
                else _PRIOR_WEIGHT_NO_MATCH
            )
            combined = (
                prior_weight * rank_prior
                + _TOKEN_RECALL_WEIGHT * token_recall
                + _BIGRAM_SCORE_WEIGHT * bigram_score
                + _SECTION_OVERLAP_WEIGHT * section_overlap
                + _TITLE_OVERLAP_WEIGHT * title_overlap
            )
            if not wants_refs and _is_bibliography_chunk(hit, body=body_text):
                combined *= _BIBLIOGRAPHY_PENALTY_FACTOR
            scored.append(RankedPassage.from_hit(hit, rerank_score=round(combined, 6)))

        scored.sort(key=lambda item: item.rerank_score, reverse=True)
        return scored[:top_k]


class HttpCrossEncoderReranker:
    """Cross-encoder HTTP reranker (Cohere/Jina/TEI/vLLM compatible) with local fallback."""

    @property
    def prefers_expanded_query(self) -> bool:
        """Cross-encoder models score focused primary queries best."""
        return False

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        model: str = "bge-reranker-v2-m3",
        timeout_seconds: float = 8.0,
        fallback: Reranker | None = None,
        http_client: httpx.AsyncClient | None = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/rerank"
        self._api_key = api_key.strip()
        self._model = model
        self._timeout = timeout_seconds
        self._fallback: Reranker = fallback or LexicalHybridReranker()
        self._client = http_client
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._remote_successes = 0
        self._fallback_count = 0

    def health_snapshot(self) -> dict[str, float | int | bool]:
        """Expose bounded reranker health telemetry without provider credentials."""
        return {
            "consecutive_failures": self._consecutive_failures,
            "circuit_open": time.monotonic() < self._circuit_open_until,
            "cooldown_seconds": self._cooldown_seconds,
            "remote_successes": self._remote_successes,
            "fallback_count": self._fallback_count,
        }

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._remote_successes += 1

    async def _fallback_after_failure(
        self,
        query: str,
        candidates: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[RankedPassage]:
        self._consecutive_failures += 1
        self._fallback_count += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._circuit_open_until = time.monotonic() + self._cooldown_seconds
            logger.warning(
                "Remote reranker circuit opened for %.1fs after %d failures",
                self._cooldown_seconds,
                self._consecutive_failures,
            )
        return await self._fallback.rerank(query, candidates, top_k=top_k)

    async def rerank(
        self,
        query: str,
        candidates: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[RankedPassage]:
        if not candidates or top_k <= 0:
            return []

        if time.monotonic() < self._circuit_open_until:
            return await self._fallback.rerank(query, candidates, top_k=top_k)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = {
            "model": self._model,
            "query": query,
            "documents": [hit.content for hit in candidates],
            "top_n": min(top_k, len(candidates)),
        }

        try:
            if self._client is not None:
                response = await self._client.post(
                    self._endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self._timeout,
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            raw_results = data.get("results")
            if not isinstance(raw_results, list):
                return await self._fallback_after_failure(query, candidates, top_k=top_k)
            if not raw_results:
                # An empty remote response is not proof that retrieval has no
                # evidence.  Preserve the candidate set through the local
                # reranker; otherwise a transient/over-strict cross-encoder
                # response turns a valid vector hit into an unconditional RAG
                # abstention.
                logger.warning(
                    "Remote reranker returned no results; preserving candidates with lexical fallback"
                )
                return await self._fallback_after_failure(query, candidates, top_k=top_k)

            ranked: list[RankedPassage] = []
            seen_indices: set[int] = set()
            wants_refs = bool(_REF_QUERY_RE.search(query))
            for entry in raw_results:
                if not isinstance(entry, dict):
                    continue
                idx = int(entry["index"])
                if idx < 0 or idx >= len(candidates) or idx in seen_indices:
                    continue
                seen_indices.add(idx)
                hit = candidates[idx]
                score = float(entry.get("relevance_score", entry.get("score", 0.0)))
                if not wants_refs and _is_bibliography_chunk(hit):
                    score = round(score * _BIBLIOGRAPHY_PENALTY_FACTOR, 6)
                ranked.append(RankedPassage.from_hit(hit, rerank_score=score))

            if not ranked:
                return await self._fallback_after_failure(query, candidates, top_k=top_k)

            ranked.sort(key=lambda item: item.rerank_score, reverse=True)
            self._record_success()
            return ranked[:top_k]
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Remote reranker rejected request with HTTP status %s; using lexical fallback",
                exc.response.status_code,
            )
            return await self._fallback_after_failure(query, candidates, top_k=top_k)
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "Remote reranker failed (%s); falling back to LexicalHybridReranker",
                type(exc).__name__,
            )
            return await self._fallback_after_failure(query, candidates, top_k=top_k)


def resolve_remote_rerank_target(
    config: RerankConfig,
    *,
    embedding_base_url: str = "",
    embedding_api_key: str = "",
) -> tuple[str, str, str] | None:
    """Resolve `(base_url, api_key, model)` from `RerankConfig` or auto-derived Jina endpoint."""
    if config.provider == "local":
        return None
    explicit_url = config.base_url.strip()
    explicit_key = config.api_key.get_secret_value().strip()
    if explicit_url:
        effective_key = explicit_key
        if (
            not effective_key
            and embedding_api_key.strip()
            and "api.jina.ai" in explicit_url.lower()
        ):
            effective_key = embedding_api_key.strip()
        effective_model = (
            "jina-reranker-v2-base-multilingual"
            if "api.jina.ai" in explicit_url.lower() and config.model == "bge-reranker-v2-m3"
            else config.model
        )
        return explicit_url, effective_key, effective_model

    if (
        config.provider == "auto"
        and "api.jina.ai" in embedding_base_url.strip().lower()
        and (explicit_key or embedding_api_key.strip())
    ):
        auto_model = (
            "jina-reranker-v2-base-multilingual"
            if config.model == "bge-reranker-v2-m3"
            else config.model
        )
        return (
            embedding_base_url.strip(),
            explicit_key or embedding_api_key.strip(),
            auto_model,
        )
    return None


def build_reranker(
    config: RerankConfig,
    *,
    allow_remote: bool = True,
    http_client: httpx.AsyncClient | None = None,
    embedding_base_url: str = "",
    embedding_api_key: str = "",
) -> Reranker:
    """Build remote HTTP cross-encoder reranker (explicit or auto-Jina) or local lexical fallback."""
    local = LexicalHybridReranker()
    if not allow_remote:
        return local
    target = resolve_remote_rerank_target(
        config,
        embedding_base_url=embedding_base_url,
        embedding_api_key=embedding_api_key,
    )
    if target is None:
        return local
    resolved_url, resolved_key, resolved_model = target
    return HttpCrossEncoderReranker(
        base_url=resolved_url,
        api_key=resolved_key,
        model=resolved_model,
        timeout_seconds=config.timeout_seconds,
        fallback=local,
        http_client=http_client,
        failure_threshold=config.failure_threshold,
        cooldown_seconds=config.cooldown_seconds,
    )
