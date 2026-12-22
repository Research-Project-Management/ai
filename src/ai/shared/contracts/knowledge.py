"""Contracts for vector embeddings and space-isolated hybrid knowledge storage."""

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


@runtime_checkable
class Embedder(Protocol):
    """Port interface for text embedding providers."""

    @property
    def dimensions(self) -> int:
        """Vector dimensionality produced by this embedder."""
        ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document chunks into dense vectors."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a search query into a dense vector."""
        ...


class KnowledgeChunkInput(BaseModel):
    """Explicit chunk payload supplied for indexing."""

    model_config = ConfigDict(frozen=True)

    chunk_index: int = Field(default=0, ge=0)
    content: str = Field(..., min_length=1)
    page: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeDocumentInput(BaseModel):
    """Canonical source document payload indexed into a Flux space."""

    model_config = ConfigDict(frozen=True)

    space_id: str = Field(..., min_length=1)
    source_type: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    title: str = ""
    url: str | None = None
    content: str = ""
    chunks: tuple[KnowledgeChunkInput, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeHit(BaseModel):
    """Ranked hybrid search match scoped strictly to a Flux space."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    source_type: str
    title: str = ""
    content: str
    score: float
    chunk_index: int = 0
    page: int | None = None
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class KnowledgeStore(Protocol):
    """Port interface for idempotent vector indexing and scoped retrieval."""

    async def upsert(self, doc: KnowledgeDocumentInput) -> int:
        """Index or replace all chunks for a source inside its `space_id`."""
        ...

    async def has_source(self, *, space_id: str, source_id: str) -> bool:
        """Return True when at least one chunk exists for `source_id` in `space_id`."""
        ...

    async def has_space_content(self, *, space_id: str) -> bool:
        """Return True when the space has at least one indexed knowledge chunk."""
        ...

    async def search(
        self,
        *,
        space_id: str,
        query: str,
        limit: int = 5,
        source_types: Sequence[str] = (),
        source_ids: Sequence[str] = (),
    ) -> list[KnowledgeHit]:
        """Search indexed chunks isolated strictly to `space_id`."""
        ...

    async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
        """Delete all chunks belonging to one source in `space_id`."""
        ...

    async def delete_space(self, *, space_id: str) -> bool:
        """Delete all indexed knowledge chunks belonging to `space_id`."""
        ...


@runtime_checkable
class SnapshotAwareKnowledgeStore(Protocol):
    """Optional store capability for checking an indexed source snapshot."""

    async def has_source_snapshot(
        self,
        *,
        space_id: str,
        source_id: str,
        source_revision: str | None = None,
        content_hash: str | None = None,
    ) -> bool:
        """Return True only when the requested source snapshot is indexed in the space."""
        ...


@runtime_checkable
class NeighborChunkProvider(Protocol):
    """Optional capability protocol for fetching contiguous neighbor chunks within a space."""

    async def fetch_neighbor_chunks(
        self,
        *,
        space_id: str,
        requests: Sequence[tuple[str, str, tuple[int, ...]]],
    ) -> list[KnowledgeHit]:
        """Fetch specific `(source_type, source_id, chunk_indices)` chunks inside `space_id`."""
        ...


@runtime_checkable
class SourceDocumentReader(Protocol):
    """Optional capability protocol for ordered full-source, section, or page chunk reading."""

    async def fetch_source_chunks(
        self,
        *,
        space_id: str,
        source_ids: Sequence[str],
        max_chunks: int = 128,
    ) -> list[KnowledgeHit]:
        """Fetch indexed chunks for `source_ids` inside `space_id` ordered by `(source_id, chunk_index)`."""
        ...


__all__ = [
    "Embedder",
    "KnowledgeChunkInput",
    "KnowledgeDocumentInput",
    "KnowledgeHit",
    "KnowledgeStore",
    "NeighborChunkProvider",
    "SnapshotAwareKnowledgeStore",
]
