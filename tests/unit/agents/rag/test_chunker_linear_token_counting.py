"""Seam tests verifying linear O(N) token counting in MarkdownStructureChunker."""

from __future__ import annotations

import pytest

from ai.agents.rag.capabilities.ingestion.chunker import MarkdownStructureChunker
from ai.agents.rag.capabilities.ingestion.contracts import ParsedDocument, ParsedPage
from ai.shared.resilience.complexity import (
    COMPLEXITY_CONTRACTS,
    RAG_CHUNKING_CONTRACT,
    RAG_RETRIEVAL_CONTRACT,
    WEB_SEARCH_CONTRACT,
)
from ai.shared.resilience.concurrency import bounded_gather


def test_chunker_counts_tokens_linearly_without_reencoding_accumulated_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunker = MarkdownStructureChunker(chunk_size_tokens=2000, chunk_overlap_tokens=32)

    paragraphs = [
        f"Paragraph {i}: attention scaling improves latency by {i} percent." for i in range(60)
    ]
    markdown = "# Scaling Study\n\n" + "\n\n".join(paragraphs)
    doc = ParsedDocument(
        title="Scaling Paper",
        pages=(ParsedPage(page_number=1, markdown=markdown),),
    )

    encoded_chars = 0
    original_count = chunker.count_tokens

    def _counting_wrapper(text: str) -> int:
        nonlocal encoded_chars
        encoded_chars += len(text)
        return original_count(text)

    monkeypatch.setattr(chunker, "count_tokens", _counting_wrapper)

    chunks = chunker.chunk(doc)
    assert len(chunks) == 1
    assert "Paragraph 0:" in chunks[0].content
    assert "Paragraph 59:" in chunks[0].content
    # O(N) per-block counting encodes each block once (<= 1.2x markdown length),
    # whereas O(N^2) re-encoding the growing buffer encodes ~30x markdown length.
    assert encoded_chars <= int(len(markdown) * 1.25)


def test_chunker_preserves_heading_overlap_and_table_boundaries_with_tracked_counts() -> None:
    chunker = MarkdownStructureChunker(chunk_size_tokens=40, chunk_overlap_tokens=8)
    markdown = (
        "## Results\n\n"
        "First finding about sparse attention reducing KV cache memory footprint significantly.\n\n"
        "Second finding about quantization preserving downstream reasoning accuracy across tasks.\n\n"
        "| Model | Score |\n"
        "| --- | --- |\n"
        "| Flux-A | 91.2 |\n"
        "| Flux-B | 94.5 |"
    )
    doc = ParsedDocument(
        title="Eval",
        pages=(ParsedPage(page_number=2, markdown=markdown),),
    )

    chunks = chunker.chunk(doc)
    assert len(chunks) >= 2
    assert all(c.page == 2 for c in chunks)
    assert any("| Flux-B | 94.5 |" in c.content for c in chunks)
    assert all(c.metadata.get("section") == "Results" for c in chunks)


def test_hot_path_complexity_contracts_are_explicit_and_bounded() -> None:
    assert [contract.name for contract in COMPLEXITY_CONTRACTS] == [
        "rag.retrieval",
        "rag.chunking",
        "web_search.fetch",
    ]
    assert RAG_CHUNKING_CONTRACT.time == "O(N)"
    assert RAG_RETRIEVAL_CONTRACT.max_items == 256
    assert WEB_SEARCH_CONTRACT.max_items == 10


@pytest.mark.asyncio
async def test_bounded_gather_preserves_order_and_caps_active_workers() -> None:
    active = 0
    peak = 0

    async def worker(value: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await __import__("asyncio").sleep(0)
        active -= 1
        return value * 2

    assert await bounded_gather(range(8), worker, limit=3) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert peak <= 3
