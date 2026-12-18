"""Agent-to-agent handoff and evidence contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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

    @model_validator(mode="after")
    def validate_completed_evidence(self) -> "AgentHandoff":
        if self.status == "completed" and not self.evidence:
            raise ValueError("completed handoff requires evidence")
        return self


__all__ = ["AgentHandoff", "EvidenceItem"]
