"""Source material and locators used to support RAG claims."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.knowledge_ports import RankedPassage

EvidenceType = Literal["text", "table", "figure", "equation", "unknown"]


class SourceLocator(BaseModel):
    """Stable location of evidence inside one source version."""

    model_config = ConfigDict(frozen=True)

    source_id: str = Field(..., min_length=1)
    source_version: str | None = None
    source_revision: str | None = None
    content_hash: str | None = None
    ingestion_version: str | None = None
    page: int | None = Field(default=None, ge=1)
    locator: str | None = None


class Evidence(BaseModel):
    """A retrieved source fragment preserved for claim verification."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(..., min_length=1)
    locator: SourceLocator
    content: str = Field(..., min_length=1)
    evidence_type: EvidenceType = "text"
    title: str = ""
    url: str | None = None
    extraction_quality: float | None = Field(default=None, ge=0.0, le=1.0)


def from_passage(passage: RankedPassage) -> Evidence:
    """Convert a retrieved passage into a stable grounding record."""
    raw_version = (
        passage.metadata.get("source_version")
        or passage.metadata.get("revision")
        or passage.metadata.get("file_hash")
    )
    source_version = raw_version if isinstance(raw_version, str) and raw_version.strip() else None
    raw_revision = passage.metadata.get("source_revision") or passage.metadata.get("revision")
    source_revision = (
        raw_revision if isinstance(raw_revision, str) and raw_revision.strip() else None
    )
    raw_hash = passage.metadata.get("content_hash") or passage.metadata.get("file_hash")
    content_hash = raw_hash if isinstance(raw_hash, str) and raw_hash.strip() else None
    raw_ingestion_version = passage.metadata.get("ingestion_version")
    ingestion_version = (
        raw_ingestion_version
        if isinstance(raw_ingestion_version, str) and raw_ingestion_version.strip()
        else None
    )
    raw_quality = passage.metadata.get("extraction_quality")
    extraction_quality = (
        float(raw_quality)
        if isinstance(raw_quality, (int, float)) and 0.0 <= float(raw_quality) <= 1.0
        else None
    )
    raw_type = passage.metadata.get("evidence_type")
    evidence_type = raw_type if raw_type in {"text", "table", "figure", "equation"} else "text"
    version_key = source_version or "current"
    return Evidence(
        evidence_id=f"{passage.source_id}@{version_key}:{passage.chunk_index}",
        locator=SourceLocator(
            source_id=passage.source_id,
            source_version=source_version,
            source_revision=source_revision,
            content_hash=content_hash,
            ingestion_version=ingestion_version,
            page=passage.page,
            locator=f"chunk:{passage.chunk_index}",
        ),
        content=passage.content,
        evidence_type=evidence_type,
        title=passage.title,
        url=passage.url,
        extraction_quality=extraction_quality,
    )
