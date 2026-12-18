"""Write-side ingestion pipeline orchestrating parsing, chunking, and upsert."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import quote

from ai.agents.rag.capabilities.ingestion.chunker import MarkdownStructureChunker
from ai.agents.rag.capabilities.ingestion.contracts import (
    ParsedDocument,
    ParsedPage,
)
from ai.agents.rag.capabilities.ingestion.digest import upsert_timeline_digest
from ai.agents.rag.capabilities.ingestion.parsers import (
    ParserRegistry,
    PdfMarkdownParser,
)
from ai.agents.rag.capabilities.retrieval.hot_cache import SourceChunkCache
from ai.shared.contracts.knowledge import (
    KnowledgeChunkInput,
    KnowledgeDocumentInput,
    KnowledgeHit,
    KnowledgeStore,
)
from ai.shared.contracts.knowledge_ports import (
    IngestDocumentRequest,
    IngestResult,
    TimelineDigestResult,
    TimelineEventInput,
)
from ai.shared.resilience.mutations import (
    MutationRecord,
    record_irreversible_mutation,
    record_turn_mutation,
)


def _doc_to_knowledge_hits(doc: KnowledgeDocumentInput) -> list[KnowledgeHit]:
    return [
        KnowledgeHit(
            source_id=doc.source_id,
            source_type=doc.source_type,
            title=doc.title,
            content=chunk.content,
            score=0.5,
            chunk_index=chunk.chunk_index,
            page=chunk.page,
            url=doc.url,
            metadata={**doc.metadata, **chunk.metadata},
        )
        for chunk in doc.chunks
    ]


class IngestionPipeline:
    """Deep module translating raw files or Markdown text into indexed Qdrant vectors."""

    def __init__(
        self,
        *,
        parser_registry: ParserRegistry,
        chunker: MarkdownStructureChunker,
        knowledge_store: KnowledgeStore,
        max_file_bytes: int = 20 * 1024 * 1024,
        max_pages: int = 300,
        on_space_mutated: Callable[[str], Awaitable[None]] | None = None,
        source_chunk_cache: SourceChunkCache | None = None,
    ) -> None:
        self._parser_registry = parser_registry
        self._chunker = chunker
        self._knowledge_store = knowledge_store
        self._max_file_bytes = max_file_bytes
        self._max_pages = max_pages
        self._on_space_mutated = on_space_mutated
        self._source_chunk_cache = source_chunk_cache

    @property
    def max_file_bytes(self) -> int:
        return self._max_file_bytes

    @property
    def max_pages(self) -> int:
        return self._max_pages

    def _parse_and_chunk(
        self,
        request: IngestDocumentRequest,
    ) -> tuple[str, int, list[KnowledgeChunkInput], dict[str, object]]:
        if request.raw_bytes is not None:
            parser = self._parser_registry.resolve(
                filename=request.filename,
                mime_type=request.mime_type,
            )
            if isinstance(parser, PdfMarkdownParser):
                parsed = parser.parse_bytes(
                    request.raw_bytes,
                    filename=request.filename,
                    max_pages=self._max_pages,
                )
            else:
                parsed = parser.parse_bytes(request.raw_bytes, filename=request.filename)
            if len(parsed.pages) > self._max_pages:
                raise ValueError(
                    f"Document has {len(parsed.pages)} pages, exceeding max_pages={self._max_pages}"
                )
        else:
            parsed = ParsedDocument(
                title=request.title,
                pages=(ParsedPage(page_number=None, markdown=request.content),),
            )

        resolved_title = (request.title or parsed.title or request.filename).strip()
        chunks = self._chunker.chunk(parsed, title=resolved_title)
        return resolved_title, len(parsed.pages), chunks, dict(parsed.metadata)

    async def _prepare_document(
        self,
        request: IngestDocumentRequest,
    ) -> tuple[KnowledgeDocumentInput, int]:
        if request.raw_bytes is not None:
            if len(request.raw_bytes) == 0:
                raise ValueError("Uploaded file is empty")
            if len(request.raw_bytes) > self._max_file_bytes:
                raise ValueError(
                    f"File size {len(request.raw_bytes)} exceeds max_file_bytes={self._max_file_bytes}"
                )
        elif not request.content.strip():
            raise ValueError("Either raw_bytes or non-empty content must be provided")

        resolved_title, pages_parsed, chunks, parsed_metadata = await asyncio.to_thread(
            self._parse_and_chunk,
            request,
        )
        if not chunks:
            raise ValueError("Document yielded no extractable text chunks")

        doc_metadata = {**parsed_metadata, **request.metadata}
        content_bytes = (
            request.raw_bytes if request.raw_bytes is not None else request.content.encode("utf-8")
        )
        if content_bytes and not doc_metadata.get("content_hash"):
            doc_metadata["content_hash"] = f"sha256:{hashlib.sha256(content_bytes).hexdigest()}"
        if pages_parsed > 0:
            doc_metadata["total_pages"] = pages_parsed

        doc = KnowledgeDocumentInput(
            space_id=request.space_id,
            source_type=request.source_type,
            source_id=request.source_id,
            title=resolved_title,
            url=request.url,
            chunks=tuple(chunks),
            metadata=doc_metadata,
        )
        return doc, pages_parsed

    async def _warm_hot_cache(self, doc: KnowledgeDocumentInput) -> None:
        if self._source_chunk_cache is None:
            return
        await self._source_chunk_cache.put_source_chunks(
            space_id=doc.space_id,
            source_id=doc.source_id,
            hits=_doc_to_knowledge_hits(doc),
            ephemeral=bool(doc.metadata.get("ephemeral")),
        )

    async def parse_to_hot_cache(
        self,
        request: IngestDocumentRequest,
        *,
        persist_to_vector_store: bool = True,
    ) -> tuple[IngestResult, KnowledgeDocumentInput | None]:
        """Parse & chunk in worker thread and populate Hot RAM/Redis immediately without blocking on Qdrant."""
        doc, pages_parsed = await self._prepare_document(request)
        await self._warm_hot_cache(doc)
        result = IngestResult(
            space_id=doc.space_id,
            source_type=doc.source_type,
            source_id=doc.source_id,
            title=doc.title,
            pages_parsed=pages_parsed,
            chunks_indexed=len(doc.chunks),
        )
        return result, (doc if persist_to_vector_store else None)

    async def persist_prepared(self, doc: KnowledgeDocumentInput) -> int:
        """Persist a pre-chunked document to KnowledgeStore, bump corpus epoch, and refresh hot cache."""
        existed = await self._knowledge_store.has_source(
            space_id=doc.space_id,
            source_id=doc.source_id,
        )
        chunks_indexed = await self._knowledge_store.upsert(doc)
        source_path = (
            f"/api/v1/knowledge/{quote(doc.source_type, safe='')}/"
            f"{quote(doc.source_id, safe='')}?space_id={quote(doc.space_id, safe='')}"
        )
        if existed:
            record_irreversible_mutation(
                tool="rag_ingest",
                entity_type="knowledge_source",
                entity_id=doc.source_id,
                label=doc.title or doc.source_id,
                agent="rag",
            )
        else:
            record_turn_mutation(
                MutationRecord(
                    tool="rag_ingest",
                    agent="rag",
                    operation="create",
                    entity_type="knowledge_source",
                    entity_id=doc.source_id,
                    space_id=doc.space_id,
                    label=doc.title or doc.source_id,
                    undo_method="DELETE",
                    undo_path=source_path,
                )
            )
        if self._on_space_mutated is not None:
            await self._on_space_mutated(doc.space_id)
        if self._source_chunk_cache is not None:
            await self._warm_hot_cache(doc)
        return chunks_indexed

    async def ingest(self, request: IngestDocumentRequest) -> IngestResult:
        """Parse, structure-chunk in worker thread, and idempotently upsert into KnowledgeStore."""
        doc, pages_parsed = await self._prepare_document(request)
        await self._warm_hot_cache(doc)
        if bool(doc.metadata.get("ephemeral")):
            chunks_indexed = len(doc.chunks)
        else:
            chunks_indexed = await self.persist_prepared(doc)
        return IngestResult(
            space_id=request.space_id,
            source_type=request.source_type,
            source_id=request.source_id,
            title=doc.title,
            pages_parsed=pages_parsed,
            chunks_indexed=chunks_indexed,
        )

    async def ingest_timeline_digest(
        self,
        *,
        space_id: str,
        digest_source_id: str,
        period_label: str,
        events: Sequence[TimelineEventInput],
    ) -> TimelineDigestResult:
        """Compile chronological project events into an indexed `timeline_digest`."""
        res = await upsert_timeline_digest(
            self._knowledge_store,
            space_id=space_id,
            digest_source_id=digest_source_id,
            period_label=period_label,
            events=events,
        )
        record_irreversible_mutation(
            tool="rag_timeline_digest",
            entity_type="knowledge_source",
            entity_id=digest_source_id,
            label=digest_source_id,
            agent="rag",
        )
        if self._on_space_mutated is not None:
            await self._on_space_mutated(res.space_id)
        return res
