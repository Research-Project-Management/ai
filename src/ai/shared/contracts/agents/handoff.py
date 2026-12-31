"""Agent-to-agent handoff and evidence contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.contracts.routing.delegation import DelegationRequest
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class EvidenceItem(BaseModel):
    """Source-backed claim attached to an agent handoff."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION

    source_id: str = Field(..., min_length=1)
    claim: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0, le=1)
    excerpt: str = ""
    freshness: str | None = None


class AgentHandoff(BaseModel):
    """Immutable result passed between a specialist and its consumer."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION

    task_id: str = Field(..., min_length=1)
    parent_task_id: str | None = None
    source_agent: str = Field(..., min_length=1)
    target_agent: str = Field(..., min_length=1)
    status: Literal["in_progress", "completed", "failed", "blocked"] = "completed"
    output: str = ""
    evidence: tuple[EvidenceItem, ...] = ()
    confidence: float = Field(default=0, ge=0, le=1)
    unresolved_questions: tuple[str, ...] = ()
    next_action: str | None = None
    delegation_requests: tuple[DelegationRequest, ...] = ()

    @model_validator(mode="after")
    def validate_completed_evidence(self) -> "AgentHandoff":
        if self.status == "completed" and not self.evidence:
            raise ValueError("completed handoff requires evidence")
        return self


class BlackboardEntry(BaseModel):
    """Typed round record derived from an agent handoff."""

    model_config = ConfigDict(frozen=True)

    entry_id: str = Field(..., min_length=1)
    producer: str = Field(..., min_length=1)
    task_id: str = ""
    round_index: int = Field(default=1, ge=1)
    visibility: Literal["public_safe", "space_private"] = "space_private"
    summary: str = ""
    verified_ids: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    citation_ids: tuple[str, ...] = ()
    unresolved_questions: tuple[str, ...] = ()
    abstained: bool = False
    delegation_requests: tuple[DelegationRequest, ...] = ()

__all__ = ["AgentHandoff", "BlackboardEntry", "EvidenceItem"]
