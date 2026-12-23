"""Request, response, and operational schemas aligned with Flux Spaces."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.health import ComponentStatus
from ai.shared.contracts.knowledge import KnowledgeHit
from ai.shared.contracts.knowledge_ports import IngestionJobStatus, TimelineEventInput
from ai.shared.contracts.output import AIResponse
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.catalog import ModelCatalogEntry
from ai.shared.output.response import compile_response
from ai.shared.resilience.mutations import RevertStepResult
from ai.shared.workflow.rewind import CheckpointSummary


class ChatMessageInput(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    """Inbound AI chat payload (stateful when `chat_id` set, stateless otherwise)."""

    model_config = ConfigDict(extra="ignore")

    messages: list[ChatMessageInput] = Field(..., min_length=1)
    space_id: str = Field(..., min_length=1)
    chat_id: str | None = None
    stateless: bool = False
    page_id: str | None = None
    document_ids: list[str] = Field(default_factory=list, max_length=5)
    intent_hint: str | None = None
    grounding_required: bool = False
    evidence_scope: Literal["space", "web", "any"] | None = None
    model_id: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)


class ResumeRequest(BaseModel):
    """HITL resume payload scoped by `space_id` and `chat_id`."""

    model_config = ConfigDict(extra="ignore")

    decision: Any
    space_id: str = Field(..., min_length=1)
    chat_id: str = Field(..., min_length=1)
    page_id: str | None = None
    document_ids: list[str] = Field(default_factory=list, max_length=5)
    model_id: str | None = None
    grounding_required: bool = False
    evidence_scope: Literal["space", "web", "any"] | None = None
    context: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    response: AIResponse | None = None
    content: str = Field(default="", exclude=True)
    route: str = Field(default="direct", exclude=True)
    status: Literal["completed", "interrupted", "error"] = Field(default="completed", exclude=True)
    outcome: Literal[
        "completed",
        "needs_clarification",
        "abstained",
        "operational_error",
        "policy_blocked",
        "interrupted",
    ] = Field(default="completed", exclude=True)
    citations: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    artifacts: dict[str, Any] = Field(default_factory=dict, exclude=True)
    interrupts: list[Any] = Field(default_factory=list, exclude=True)
    usage: RunUsage = Field(default_factory=RunUsage, exclude=True)
    harness_telemetry: HarnessTelemetry = Field(default_factory=HarnessTelemetry, exclude=True)
    stateless: bool = Field(default=False, exclude=True)
    trace_id: str = Field(default="", exclude=True)

    @model_validator(mode="after")
    def _ensure_response_envelope(self) -> "ChatResponse":
        """Expose the canonical v2 envelope while preserving legacy fields."""
        if self.response is None:
            self.response = compile_response(
                status=self.status,
                content=self.content,
                route=self.route,
                outcome=self.outcome,
                citations=self.citations,
                artifacts=self.artifacts,
                trace_id=self.trace_id,
                usage=self.usage,
                interrupts=self.interrupts,
                stateless=self.stateless,
            )
        return self


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    app_env: str
    components: list[ComponentStatus] = Field(default_factory=list)


class ThreadStateResponse(BaseModel):
    chat_id: str
    space_id: str
    exists: bool
    status: Literal["empty", "idle", "running", "interrupted"]
    active_run_id: str | None = None
    last_seq: int = 0
    message_count: int = 0
    route: str | None = None
    interrupts: list[Any] = Field(default_factory=list)


class ThreadCancelResponse(BaseModel):
    chat_id: str
    space_id: str
    status: Literal["cancelling"] = "cancelling"


class ThreadDeleteResponse(BaseModel):
    chat_id: str
    space_id: str
    deleted: bool


class SpaceThreadsDeleteResponse(BaseModel):
    space_id: str
    deleted_threads: int


class TurnRevertRequest(BaseModel):
    entity_ids: list[str] | None = None


class TurnRevertResponse(BaseModel):
    trace_id: str
    space_id: str
    reverted_count: int
    results: list[RevertStepResult] = Field(default_factory=list)


class ThreadCheckpointsResponse(BaseModel):
    chat_id: str
    space_id: str
    checkpoints: list[CheckpointSummary] = Field(default_factory=list)


class ThreadRewindRequest(BaseModel):
    checkpoint_id: str = Field(..., min_length=1)
    revert_trace_ids: list[str] = Field(default_factory=list)


class ThreadRewindResponse(BaseModel):
    chat_id: str
    space_id: str
    target_checkpoint_id: str
    new_checkpoint_id: str
    message_count: int
    reverted_count: int = 0
    revert_results: list[RevertStepResult] = Field(default_factory=list)


class KnowledgeChunkRequest(BaseModel):
    chunk_index: int = Field(default=0, ge=0)
    content: str = Field(..., min_length=1)
    page: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeUpsertRequest(BaseModel):
    space_id: str = Field(..., min_length=1)
    source_type: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    title: str = ""
    url: str | None = None
    content: str = ""
    chunks: list[KnowledgeChunkRequest] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeUpsertResponse(BaseModel):
    space_id: str
    source_type: str
    source_id: str
    chunks_indexed: int


class KnowledgeIngestResponse(BaseModel):
    job_id: str
    status: IngestionJobStatus
    space_id: str
    source_type: str
    source_id: str
    title: str = ""
    pages_parsed: int = 0
    chunks_indexed: int = 0
    error: str = ""


class KnowledgeSearchRequest(BaseModel):
    space_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    limit: int = Field(default=5, ge=1, le=50)
    source_types: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class KnowledgeSearchResponse(BaseModel):
    hits: list[KnowledgeHit] = Field(default_factory=list)


class KnowledgeDeleteResponse(BaseModel):
    space_id: str
    deleted: bool = True
    source_type: str | None = None
    source_id: str | None = None


class KnowledgeTimelineDigestRequest(BaseModel):
    """Payload to compile and index an episodic project timeline digest."""

    space_id: str = Field(..., min_length=1)
    digest_source_id: str = Field(..., min_length=1)
    period_label: str = Field(..., min_length=1)
    events: list[TimelineEventInput] = Field(..., min_length=1)


class KnowledgeTimelineDigestResponse(BaseModel):
    space_id: str
    digest_source_id: str
    period_label: str
    events_included: int
    chunks_indexed: int


class AgentInfoResponse(BaseModel):
    name: str
    description: str
    capabilities: list[str] = Field(default_factory=list)
    timeout_seconds: float


class AgentListResponse(BaseModel):
    agents: list[AgentInfoResponse] = Field(default_factory=list)


class ModelListResponse(BaseModel):
    models: list[ModelCatalogEntry] = Field(default_factory=list)
