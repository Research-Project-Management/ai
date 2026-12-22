"""Post-generation output validation port and draft value."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem


class DraftOutput(BaseModel):
    """Immutable output draft passed through output guards before delivery."""

    model_config = ConfigDict(frozen=True)

    content: str
    citations: tuple[CitationItem, ...] = ()
    artifacts: dict[str, Any] = Field(default_factory=dict)
    agent_outputs: tuple[AgentResult, ...] = ()


AnswerBlockType = Literal[
    "paragraph",
    "heading",
    "bullets",
    "steps",
    "table",
    "code",
    "quote",
    "callout",
    "question",
    "citation",
    "warning",
    "uncertainty",
    "diff",
    "approval",
    "progress",
    "error",
]
AnswerStance = Literal[
    "supported",
    "mixed",
    "insufficient_evidence",
    "refused",
    "needs_clarification",
]
AnswerClaimSupport = Literal["supported", "partially_supported", "unsupported", "contradicted"]
UncertaintyLevel = Literal["none", "low", "medium", "high"]
UncertaintyReason = Literal[
    "missing_evidence",
    "ambiguous_intent",
    "conflicting_sources",
    "stale_data",
    "model_limit",
]
FollowUpKind = Literal["none", "clarification", "approval", "retry", "browse_more"]


class AnswerBlock(BaseModel):
    """Renderable user-facing unit; content is deliberately provider-neutral."""

    id: str
    type: AnswerBlockType
    content: Any
    claim_ids: list[str] = Field(default_factory=list)


class AnswerClaim(BaseModel):
    """Atomic assertion that can be linked to one or more evidence records."""

    id: str
    text: str
    support: AnswerClaimSupport
    citation_ids: list[str] = Field(default_factory=list)


class AnswerUncertainty(BaseModel):
    level: UncertaintyLevel
    reason: UncertaintyReason
    user_action: Literal["clarify", "provide_source", "verify_externally", "none"]


class AnswerFollowUp(BaseModel):
    kind: FollowUpKind
    question: str | None = None
    options: list[str] = Field(default_factory=list)


class AnswerProvenance(BaseModel):
    """Traceable origin summary for a rendered answer."""

    agents: list[str] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    trace_id: str = ""


class AnswerQuality(BaseModel):
    """Explicit quality signals; absence of evidence never becomes confidence."""

    schema_valid: bool = True
    grounded: bool = False
    language: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class OutputValidation(BaseModel):
    """Machine-readable validation result for task-specific output constraints."""

    schema_valid: bool = True
    constraints_passed: bool = True
    checks: list[dict[str, Any]] = Field(default_factory=list)


ResponseKind = Literal[
    "conversation_answer",
    "research_answer",
    "comparison",
    "clarification",
    "citation_report",
    "document_patch",
    "action_proposal",
    "action_result",
    "refusal",
    "uncertainty",
    "error",
]


class AIResponse(BaseModel):
    """Typed source of truth shared by HTTP, SSE, persistence, and UI adapters."""

    kind: ResponseKind = "conversation_answer"
    status: Literal["completed", "interrupted", "error"]
    stance: AnswerStance | None = None
    summary: str = ""
    route: str = "direct"
    outcome: str = "completed"
    blocks: list[AnswerBlock] = Field(default_factory=list)
    claims: list[AnswerClaim] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    validation: OutputValidation = Field(default_factory=OutputValidation)
    quality: AnswerQuality = Field(default_factory=AnswerQuality)
    provenance: AnswerProvenance = Field(default_factory=AnswerProvenance)
    error: ResponseError | None = None
    uncertainty: AnswerUncertainty | None = None
    follow_up: AnswerFollowUp | None = None
    artifacts: dict[str, Any] = Field(default_factory=dict)
    interrupts: list[Any] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    stateless: bool = False


class ResponseError(BaseModel):
    """Provider-neutral user-safe error contract."""

    code: str
    message: str
    retryable: bool = False
    action: Literal["retry", "clarify", "provide_source", "reauthenticate", "none"] = "none"


class OutputGuard(Protocol):
    """Verify or transform a draft before it is delivered to the caller."""

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput: ...


__all__ = [
    "AnswerBlock",
    "AnswerBlockType",
    "AnswerClaim",
    "AnswerClaimSupport",
    "AnswerFollowUp",
    "AnswerProvenance",
    "AnswerQuality",
    "AIResponse",
    "OutputValidation",
    "ResponseKind",
    "AnswerStance",
    "AnswerUncertainty",
    "DraftOutput",
    "OutputGuard",
    "ResponseError",
]
