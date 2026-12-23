"""RAG ingestion mutation journaling tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.api.kernel.knowledge_compensation import KnowledgeCompensationTransport
from ai.shared.contracts.knowledge import KnowledgeDocumentInput
from ai.shared.resilience.journal_store import MemoryJournal
from ai.shared.resilience.mutations import bind_turn_journal


class _Store:
    def __init__(self) -> None:
        self.deleted: list[tuple[str, str, str]] = []

    async def has_source(self, *, space_id: str, source_id: str) -> bool:
        return False

    async def upsert(self, doc: KnowledgeDocumentInput) -> int:
        return len(doc.chunks)

    async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
        self.deleted.append((space_id, source_type, source_id))
        return True


@pytest.mark.asyncio
async def test_new_ingestion_registers_source_delete_compensation() -> None:
    store = _Store()
    pipeline = IngestionPipeline(
        parser_registry=cast(Any, None),
        chunker=cast(Any, None),
        knowledge_store=cast(Any, store),
    )
    doc = KnowledgeDocumentInput(
        space_id="space-1",
        source_type="paper",
        source_id="paper-1",
        title="Paper 1",
        chunks=({"chunk_index": 0, "content": "text"},),
    )
    journal = MemoryJournal()

    with bind_turn_journal(journal, space_id="space-1", trace_id="trace-rag"):
        await pipeline.persist_prepared(doc)

    records = journal.list_mutations("space-1", "trace-rag")
    assert len(records) == 1
    assert records[0].agent == "rag"
    assert records[0].operation == "create"
    assert records[0].undo_method == "DELETE"
    assert "paper-1" in records[0].undo_path


@pytest.mark.asyncio
async def test_rag_compensation_deletes_from_ai_store() -> None:
    store = _Store()
    container = SimpleNamespace(
        knowledge_store=store,
        retrieval_engine=None,
        cache_redis_client=None,
        redis_client=None,
    )
    transport = KnowledgeCompensationTransport(cast(Any, container))

    result = await transport.request(
        "DELETE",
        "/api/v1/knowledge/paper/paper-1?space_id=space-1",
    )

    assert result["deleted"] is True
    assert store.deleted == [("space-1", "paper", "paper-1")]
