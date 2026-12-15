"""Relationships between claims and supporting evidence."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SupportStatus = Literal["pending", "supported", "partial", "contradicted", "insufficient"]


class SupportLink(BaseModel):
    """Assessment linking one claim to one or more evidence records."""

    model_config = ConfigDict(frozen=True)

    claim_id: str = Field(..., min_length=1)
    evidence_ids: tuple[str, ...] = ()
    status: SupportStatus
    rationale: str = ""
