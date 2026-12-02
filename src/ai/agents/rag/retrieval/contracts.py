"""Contracts for multi-query retrieval, cross-encoder reranking, and reverse repacking."""

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.citations import format_citation_snippet
from ai.shared.contracts.agent_spec import CitationItem
from ai.shared.contracts.knowledge import KnowledgeHit


class RankedPassage(BaseModel):
    """Immutable evidence passage scored by both hybrid retrieval and reranking."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    source_type: str
    title: str = ""
    content: str
    rerank_score: float
    retrieval_score: float
    chunk_index: int = 0
    page: int | None = None
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_hit(cls, hit: KnowledgeHit, *, rerank_score: float) -> "RankedPassage":
        """Project a KnowledgeHit into a RankedPassage with the given rerank score."""
        return cls(
            source_id=hit.source_id,
            source_type=hit.source_type,
            title=hit.title,
            content=hit.content,
            rerank_score=rerank_score,
            retrieval_score=hit.score,
            chunk_index=hit.chunk_index,
            page=hit.page,
            url=hit.url,
            metadata=hit.metadata,
        )

    def to_citation(self, *, max_snippet_chars: int = 280) -> CitationItem:
        """Convert passage into a grounded CitationItem using unprefixed snippet text."""
        raw_text = str(self.metadata.get("raw_content") or self.content).strip()
        return CitationItem(
            source_id=self.source_id,
            title=self.title,
            url=self.url,
            page=self.page,
            snippet=format_citation_snippet(raw_text, max_chars=max_snippet_chars),
        )

    def to_knowledge_hit(self) -> KnowledgeHit:
        """Project ranked passage back to KnowledgeHit schema for /knowledge/search."""
        return KnowledgeHit(
            source_id=self.source_id,
            source_type=self.source_type,
            title=self.title,
            content=self.content,
            score=self.rerank_score,
            chunk_index=self.chunk_index,
            page=self.page,
            url=self.url,
            metadata=self.metadata,
        )


@runtime_checkable
class Reranker(Protocol):
    """Port interface for scoring candidate passages against a user query.

    Implementations that benefit from expanded multi-query terms (e.g. lexical rerankers) may
    implement `ExpandedQueryReranker` (`prefers_expanded_query: bool = True`).
    """

    async def rerank(
        self,
        query: str,
        candidates: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[RankedPassage]:
        """Return candidate passages sorted in descending order of relevance."""
        ...


@runtime_checkable
class ExpandedQueryReranker(Protocol):
    """Optional capability protocol for rerankers declaring expanded-query preference."""

    @property
    def prefers_expanded_query(self) -> bool:
        """Whether this reranker benefits from expanded multi-query terms rather than raw query."""
        ...


class RetrievalQuery(BaseModel):
    """Immutable query specification accepted by RetrievalEngine."""

    model_config = ConfigDict(frozen=True)

    space_id: str = Field(..., min_length=1)
    primary_query: str = Field(..., min_length=1)
    expanded_queries: tuple[str, ...] = ()
    source_types: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    candidate_pool_size: int | None = None
    top_k: int | None = None
    min_score: float | None = None


class RetrievalBatch(BaseModel):
    """Immutable retrieval output offering both reverse-repacked and descending views."""

    model_config = ConfigDict(frozen=True)

    passages: tuple[RankedPassage, ...]
    ranked_desc: tuple[RankedPassage, ...]
    total_candidates: int = 0
