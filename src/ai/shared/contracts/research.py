"""Canonical research-domain contracts shared by specialist agents.

These models describe the business handoff between the orchestrator and the
research agents. They deliberately do not depend on an agent implementation,
API schema, or persistence adapter.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai.shared.contracts.identity.space import validate_canonical_space_id
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)

SourceKind = Literal["library", "upload", "web", "scholar"]
TaskStatus = Literal["planned", "running", "completed", "blocked", "failed"]
EvidenceStatus = Literal["sufficient", "partial", "insufficient"]
ProposalStatus = Literal["proposed", "accepted", "rejected"]


class ResearchRequest(BaseModel):
    """User's research objective and the scope in which it must be answered."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    request_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    space_id: str = Field(..., min_length=1)
    space_type: Literal["personal", "project"]
    output_kind: Literal["answer", "brief", "finding", "draft"] = "answer"
    source_scope: Literal["internal", "external", "hybrid"] = "hybrid"

    @field_validator("space_id")
    @classmethod
    def _require_canonical_space_id(cls, value: str) -> str:
        return validate_canonical_space_id(value)


class ResearchTask(BaseModel):
    """One bounded unit of research assigned to one specialist."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    task_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    agent: str = Field(..., min_length=1)
    objective: str = Field(..., min_length=1)
    status: TaskStatus = "planned"
    source_ids: tuple[str, ...] = ()
    target_urls: tuple[str, ...] = ()
    read_scope: tuple[str, ...] = ()
    write_scope: tuple[str, ...] = ()


class Evidence(BaseModel):
    """A source-backed excerpt that can support or challenge a finding."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    evidence_id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    source_kind: SourceKind
    excerpt: str = Field(..., min_length=1)
    locator: str | None = None
    supports: tuple[str, ...] = ()
    contradicts: tuple[str, ...] = ()


class EvidenceSet(BaseModel):
    """Evidence returned by a specialist for one research task."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    task_id: str = Field(..., min_length=1)
    status: EvidenceStatus
    items: tuple[Evidence, ...] = ()
    missing: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()


class Finding(BaseModel):
    """A bounded conclusion whose supporting evidence is explicitly referenced."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    finding_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)
    evidence_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    confidence: float = Field(default=0, ge=0, le=1)


class SourceProposal(BaseModel):
    """A non-mutating proposal to add an external source to the Library."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    proposal_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    title: str = ""
    source_kind: Literal["web", "scholar"]
    evidence_ids: tuple[str, ...] = ()
    reason: str = Field(..., min_length=1)
    status: ProposalStatus = "proposed"


__all__ = [
    "Evidence",
    "EvidenceSet",
    "Finding",
    "ResearchRequest",
    "ResearchTask",
    "SourceProposal",
]
