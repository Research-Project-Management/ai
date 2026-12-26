"""Shared knowledge ingestion, async job, retrieval, and timeline digest ports & DTOs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.citation_snippets import format_citation_snippet
from ai.shared.contracts.knowledge import KnowledgeHit

IngestionJobStatus = Literal["queued", "running", "completed", "failed"]
IngestionJobStage = Literal["queued", "processing", "completed", "failed"]


class IngestionQueueFullError(RuntimeError):
    """Raised when active + queued ingestion tasks reach `max_queue_size`."""


class IngestDocumentRequest(BaseModel):
    """Immutable command describing a raw file or text document to ingest into a Space."""

    model_config = ConfigDict(frozen=True)

    space_id: str = Field(..., min_length=1)
    source_type: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    title: str = ""
    filename: str = ""
    mime_type: str = ""
    raw_bytes: bytes | None = None
    content: str = ""
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResult(BaseModel):
    """Immutable result summary returned after parsing, chunking, and upserting."""

    model_config = ConfigDict(frozen=True)

    space_id: str
    source_type: str
    source_id: str
    title: str
    pages_parsed: int
    chunks_indexed: int


class IngestionJobRecord(BaseModel):
    """Immutable snapshot of a single asynchronous ingestion job."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    status: IngestionJobStatus
    space_id: str
    source_type: str
    source_id: str
    title: str = ""
    pages_parsed: int = 0
    chunks_indexed: int = 0
    error: str = ""
    stage: IngestionJobStage = "queued"
    progress_percent: int = Field(default=0, ge=0, le=100)
    attempts: int = Field(default=0, ge=0)
    dead_lettered: bool = False
    created_at: str
    updated_at: str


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
    def from_hit(cls, hit: KnowledgeHit, *, rerank_score: float) -> RankedPassage:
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


class RetrievalQuery(BaseModel):
    """Immutable query specification accepted by a KnowledgeRetrievalPort."""

    model_config = ConfigDict(frozen=True)

    space_id: str = Field(..., min_length=1)
    primary_query: str = Field(..., min_length=1)
    expanded_queries: tuple[str, ...] = ()
    source_types: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    candidate_pool_size: int | None = None
    top_k: int | None = None
    min_score: float | None = None
    escalate_context: bool = False


class RetrievalBatch(BaseModel):
    """Immutable retrieval output offering both reverse-repacked and descending views."""

    model_config = ConfigDict(frozen=True)

    passages: tuple[RankedPassage, ...]
    ranked_desc: tuple[RankedPassage, ...]
    total_candidates: int = 0


class TimelineEventInput(BaseModel):
    """Canonical project event summarized inside a periodic timeline digest."""

    model_config = ConfigDict(frozen=True)

    source_id: str = Field(..., min_length=1)
    source_type: str = Field(default="project_doc", min_length=1)
    title: str = Field(..., min_length=1)
    effective_at: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    lifecycle_status: str = "active"
    supersedes_source_id: str | None = None


class TimelineDigestResult(BaseModel):
    """Result summary emitted after indexing a periodic timeline digest."""

    model_config = ConfigDict(frozen=True)

    space_id: str
    digest_source_id: str
    period_label: str
    events_included: int
    chunks_indexed: int
    markdown: str


@runtime_checkable
class KnowledgeIngestionPort(Protocol):
    """Application port for synchronous document parsing, chunking, indexing, and digests."""

    async def ingest(self, request: IngestDocumentRequest) -> IngestResult: ...

    async def ingest_timeline_digest(
        self,
        *,
        space_id: str,
        digest_source_id: str,
        period_label: str,
        events: Sequence[TimelineEventInput],
    ) -> TimelineDigestResult: ...


@runtime_checkable
class IngestionJobPort(Protocol):
    """Application port for bounded asynchronous knowledge ingestion jobs."""

    @property
    def max_file_bytes(self) -> int: ...

    async def enqueue(self, request: IngestDocumentRequest) -> IngestionJobRecord: ...

    async def get_job(self, job_id: str) -> IngestionJobRecord | None: ...

    def snapshot(self) -> dict[str, int]: ...


@runtime_checkable
class KnowledgeRetrievalPort(Protocol):
    """Application port for space-isolated hybrid search and reranking."""

    async def retrieve(self, query: RetrievalQuery) -> RetrievalBatch: ...


@runtime_checkable
class RetrievalCacheControl(Protocol):
    """Optional cache invalidation capability exposed by retrieval engines with L1/L2 caches."""

    async def invalidate_space(self, space_id: str) -> None: ...

    async def invalidate_source(self, space_id: str, source_id: str) -> None: ...


@runtime_checkable
class RetrievalCacheDiagnostics(Protocol):
    """Optional read-only cache telemetry exposed by retrieval implementations."""

    def cache_snapshot(self) -> dict[str, int]: ...


__all__ = [
    "IngestDocumentRequest",
    "IngestResult",
    "IngestionJobPort",
    "IngestionJobRecord",
    "IngestionJobStage",
    "IngestionJobStatus",
    "IngestionQueueFullError",
    "KnowledgeIngestionPort",
    "KnowledgeRetrievalPort",
    "RankedPassage",
    "RetrievalBatch",
    "RetrievalCacheControl",
    "RetrievalCacheDiagnostics",
    "RetrievalQuery",
    "TimelineDigestResult",
    "TimelineEventInput",
]
