"""Contracts for RAG document parsing, structure-aware chunking, and ingestion."""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.knowledge_ports import IngestDocumentRequest, IngestResult


class UnsupportedDocumentFormatError(ValueError):
    """Raised when an inbound file matches no registered DocumentParser."""


class ParsedPage(BaseModel):
    """One parsed page or logical section represented as clean Markdown."""

    model_config = ConfigDict(frozen=True)

    page_number: int | None = None
    markdown: str


class ParsedDocument(BaseModel):
    """Normalized parser output independent of underlying binary format."""

    model_config = ConfigDict(frozen=True)

    title: str = ""
    pages: tuple[ParsedPage, ...]
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class DocumentParser(Protocol):
    """Port interface for converting raw file bytes into structured Markdown pages."""

    @property
    def supported_extensions(self) -> frozenset[str]:
        """Lowercase dotted extensions supported by this parser (e.g. `.pdf`)."""
        ...

    @property
    def supported_mime_types(self) -> frozenset[str]:
        """Normalized lowercase MIME types supported by this parser."""
        ...

    def parse_bytes(self, data: bytes, *, filename: str = "") -> ParsedDocument:
        """Parse binary document bytes into structured Markdown pages."""
        ...


__all__ = [
    "DocumentParser",
    "IngestDocumentRequest",
    "IngestResult",
    "ParsedDocument",
    "ParsedPage",
    "UnsupportedDocumentFormatError",
]
