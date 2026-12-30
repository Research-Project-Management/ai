"""Executable complexity contracts for the AI hot paths."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ComplexityContract:
    """A module's asymptotic and resource contract."""

    name: str
    time: str
    space: str
    input_bound: str
    max_items: int
    max_concurrency: int

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("complexity contract name is required")
        if not self.time.startswith("O(") or not self.space.startswith("O("):
            raise ValueError("time and space must use Big-O notation")
        if self.max_items < 1 or self.max_concurrency < 1:
            raise ValueError("complexity bounds must be positive")


RAG_RETRIEVAL_CONTRACT = ComplexityContract(
    name="rag.retrieval",
    time="O(Q * P log P + R)",
    space="O(P + K)",
    input_bound="Q<=4, P<=256, K<=64",
    max_items=256,
    max_concurrency=4,
)
RAG_CHUNKING_CONTRACT = ComplexityContract(
    name="rag.chunking",
    time="O(N)",
    space="O(N)",
    input_bound="N<=20 MiB per document",
    max_items=20 * 1024 * 1024,
    max_concurrency=16,
)
WEB_SEARCH_CONTRACT = ComplexityContract(
    name="web_search.fetch",
    time="O(U log U)",
    space="O(U)",
    input_bound="U<=10 deep-fetch URLs per request",
    max_items=10,
    max_concurrency=4,
)
COMPLEXITY_CONTRACTS = (
    RAG_RETRIEVAL_CONTRACT,
    RAG_CHUNKING_CONTRACT,
    WEB_SEARCH_CONTRACT,
)

__all__ = [
    "COMPLEXITY_CONTRACTS",
    "ComplexityContract",
    "RAG_CHUNKING_CONTRACT",
    "RAG_RETRIEVAL_CONTRACT",
    "WEB_SEARCH_CONTRACT",
]
