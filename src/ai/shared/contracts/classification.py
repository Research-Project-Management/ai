"""Contracts for task understanding and execution policy decisions."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.routing.topology import ExecutionTopology
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class TaskUnderstanding(BaseModel):
    """Semantic facts inferred from the received request."""

    model_config = ConfigDict(frozen=True)

    intent: str = Field(..., min_length=1)
    domains: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    ambiguity: Literal["low", "medium", "high"] = "low"
    oos_status: Literal["in_scope", "uncertain", "out_of_scope"] = "in_scope"
    missing_slots: tuple[str, ...] = ()
    classification_evidence: tuple[str, ...] = ()
    confidence: float = Field(default=0, ge=0, le=1)


ContextSource = Literal[
    "user_explicit",
    "conversation",
    "space",
    "agent",
    "system_derived",
]
ContextScope = Literal["turn", "thread", "space", "user"]


class ContextFact(BaseModel):
    """A bounded context value with provenance and freshness metadata."""

    model_config = ConfigDict(frozen=True)

    value: str = Field(..., min_length=1, max_length=500)
    source: ContextSource
    scope: ContextScope
    confidence: float = Field(default=1.0, ge=0, le=1)
    updated_at: str | None = None
    expires_at: str | None = None

    def is_fresh(self, *, now: datetime | None = None) -> bool:
        """Return whether this fact has not passed its optional expiry time."""
        if not self.expires_at:
            return True
        try:
            expiry = datetime.fromisoformat(self.expires_at)
        except ValueError:
            # Invalid expiry metadata is unsafe to treat as current context.
            return False
        current = now or datetime.now(UTC)
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=UTC)
        return expiry > current


class ClassificationContext(BaseModel):
    """Bounded conversation and space context supplied to the classifier."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION

    active_topic: ContextFact | None = None
    space_id: ContextFact | None = None
    space_type: ContextFact | None = None
    project_name: ContextFact | None = None
    document_ids: tuple[ContextFact, ...] = Field(default=(), max_length=10)
    attached_sources: tuple[ContextFact, ...] = Field(default=(), max_length=10)
    conversation_summary: ContextFact | None = None
    current_artifact: ContextFact | None = None
    recent_turns: tuple[ContextFact, ...] = Field(default=(), max_length=6)
    unresolved_questions: tuple[ContextFact, ...] = Field(default=(), max_length=8)
    previous_decisions: tuple[ContextFact, ...] = Field(default=(), max_length=6)
    space_constraints: tuple[ContextFact, ...] = Field(default=(), max_length=8)
    dialogue_slots: tuple[ContextFact, ...] = Field(default=(), max_length=12)

    def prompt_payload(self, *, max_chars: int = 6_000) -> dict[str, Any]:
        """Return prioritized context data bounded for one classifier prompt."""
        fields = (
            "active_topic",
            "space_id",
            "space_type",
            "project_name",
            "attached_sources",
            "document_ids",
            "current_artifact",
            "dialogue_slots",
            "unresolved_questions",
            "recent_turns",
            "conversation_summary",
            "previous_decisions",
            "space_constraints",
        )
        payload: dict[str, Any] = {}
        for field_name in fields:
            value = getattr(self, field_name)
            if value is None or value == ():
                continue
            if isinstance(value, ContextFact) and not value.is_fresh():
                continue
            if isinstance(value, tuple):
                value = tuple(item for item in value if item.is_fresh())
                if not value:
                    continue
            payload[field_name] = (
                value.model_dump(exclude_none=True)
                if isinstance(value, ContextFact)
                else [item.model_dump(exclude_none=True) for item in value]
            )
            if len(str(payload)) > max_chars:
                payload.pop(field_name)
                break
        return payload

    def fingerprint(self) -> str:
        """Return a stable non-sensitive key for caching and trace correlation."""
        return sha256(self.model_dump_json().encode("utf-8")).hexdigest()[:16]


class ExecutionConstraints(BaseModel):
    """Policy decision describing how the understood task may be executed."""

    model_config = ConfigDict(frozen=True)

    disposition: Literal[
        "answer",
        "tool_use",
        "workflow",
        "parallel_workflow",
        "multi_agent",
        "clarify",
        "reject",
        "human_approval",
    ] = "answer"
    topology: ExecutionTopology = "single"
    complexity: Literal["simple", "moderate", "complex"] = "simple"
    risk_level: Literal["read", "propose", "write", "destructive"] = "read"
    requires_evidence: bool = False
    requires_approval: bool = False
    clarification_reason: str | None = None
    clarification_question: str | None = None


class ClassificationResult(BaseModel):
    """Complete classification output before route selection."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION

    task: TaskUnderstanding
    constraints: ExecutionConstraints

    @property
    def requires_agent(self) -> bool:
        """Return whether classified constraints require specialist execution."""
        decision = self.constraints
        return bool(
            decision.requires_evidence
            or decision.disposition
            in {"tool_use", "workflow", "parallel_workflow", "multi_agent"}
            or decision.topology != "single"
        )

    @classmethod
    def from_flat(cls, **values: object) -> ClassificationResult:
        """Build the separated contract from classifier rule fields."""
        task_fields = {
            "intent",
            "domains",
            "capabilities",
            "ambiguity",
            "oos_status",
            "missing_slots",
            "classification_evidence",
            "confidence",
        }
        task_values: dict[str, Any] = {
            key: value for key, value in values.items() if key in task_fields
        }
        execution_values: dict[str, Any] = {
            key: value for key, value in values.items() if key not in task_fields
        }
        return cls(
            task=TaskUnderstanding(**task_values),
            constraints=ExecutionConstraints(**execution_values),
        )


__all__ = [
    "ClassificationContext",
    "ClassificationResult",
    "ContextFact",
    "ContextScope",
    "ContextSource",
    "ExecutionConstraints",
    "TaskUnderstanding",
]
