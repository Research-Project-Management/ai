"""Typed evidence-bearing handoffs between orchestrator participants."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceItem(BaseModel):
    """A source-backed claim attached to an agent handoff."""

    model_config = ConfigDict(frozen=True)

    source_id: str = Field(..., min_length=1)
    claim: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0, le=1)
    excerpt: str = ""
    freshness: str | None = None


class AgentHandoff(BaseModel):
    """Immutable result passed from one agent task to its consumer."""

    model_config = ConfigDict(frozen=True)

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
    def validate_completed_evidence(self) -> AgentHandoff:
        if self.status == "completed" and not self.evidence:
            raise ValueError("completed handoff requires evidence")
        return self


__all__ = ["AgentHandoff", "EvidenceItem"]
