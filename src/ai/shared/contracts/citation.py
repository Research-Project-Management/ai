"""Transport contract for citations crossing agent and API seams."""

from pydantic import BaseModel, ConfigDict, Field


class CitationItem(BaseModel):
    """Structured provenance item returned by specialist agents."""

    model_config = ConfigDict(frozen=True)

    index: int | None = Field(default=None, ge=1)
    source_id: str = Field(..., min_length=1)
    evidence_id: str | None = None
    source_version: str | None = None
    source_revision: str | None = None
    content_hash: str | None = None
    ingestion_version: str | None = None
    locator: str | None = None
    evidence_type: str | None = None
    extraction_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    title: str = ""
    url: str | None = None
    page: int | None = None
    snippet: str = ""


__all__ = ["CitationItem"]
