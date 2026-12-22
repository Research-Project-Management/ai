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
    "bullets",
    "steps",
    "table",
    "code",
    "quote",
    "callout",
    "question",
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


class AnswerEnvelope(BaseModel):
    """Stable projection for UI and downstream clients, independent of provider output."""

    schema_version: Literal["chat.answer.v1"] = "chat.answer.v1"
    stance: AnswerStance
    summary: str
    blocks: list[AnswerBlock] = Field(default_factory=list)
    claims: list[AnswerClaim] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty: AnswerUncertainty | None = None
    follow_up: AnswerFollowUp | None = None


class ResponseMeta(BaseModel):
    """Operational metadata shared by success and error responses."""

    trace_id: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    usage: dict[str, Any] = Field(default_factory=dict)
    attempts: list[dict[str, Any]] = Field(default_factory=list)


class ResponseError(BaseModel):
    """Provider-neutral user-safe error contract."""

    code: str
    message: str
    retryable: bool = False
    action: Literal["retry", "clarify", "provide_source", "reauthenticate", "none"] = "none"


class ResponseEnvelope(BaseModel):
    """Single transport envelope for future sync, SSE, frontend, and evaluator clients."""

    schema_version: Literal["chat.response.v2"] = "chat.response.v2"
    status: Literal["completed", "interrupted", "error"]
    data: dict[str, Any] | None = None
    error: ResponseError | None = None
    meta: ResponseMeta = Field(default_factory=ResponseMeta)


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
    "AnswerEnvelope",
    "AnswerFollowUp",
    "AnswerStance",
    "AnswerUncertainty",
    "DraftOutput",
    "OutputGuard",
    "ResponseEnvelope",
    "ResponseError",
    "ResponseMeta",
]
