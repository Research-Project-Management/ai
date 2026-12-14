"""Contracts for multi-query retrieval, cross-encoder reranking, and reverse repacking."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ai.shared.contracts.knowledge import KnowledgeHit
from ai.shared.contracts.knowledge_ports import (
    RankedPassage,
    RetrievalBatch,
    RetrievalQuery,
)


@runtime_checkable
class Reranker(Protocol):
    """Port interface for scoring candidate passages against a user query."""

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


__all__ = [
    "ExpandedQueryReranker",
    "RankedPassage",
    "Reranker",
    "RetrievalBatch",
    "RetrievalQuery",
]
