"""Specialist-agent execution result contract."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.errors import AgentError
from ai.shared.contracts.research import EvidenceSet, Finding, SourceProposal
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)
from ai.shared.contracts.workflow.artifacts import ArtifactEnvelope

AgentStopReason = Literal[
    "completed", "timed_out", "cancelled", "max_steps", "interrupted", "error"
]
AgentErrorSource = Literal["upstream_llm", "backend_api", "tool", "internal"]


class AgentResult(BaseModel):
    """Normalized result returned from a specialist to the orchestrator."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    agent: str = Field(..., min_length=1)
    task_id: str = ""
    content: str = ""
    status: Literal["ok", "error"] = "ok"
    stop_reason: AgentStopReason = "completed"
    error_source: AgentErrorSource | None = None
    error: str | None = None
    error_detail: AgentError | None = None
    citations: tuple[CitationItem, ...] = ()
    evidence_set: EvidenceSet | None = None
    finding: Finding | None = None
    source_proposals: tuple[SourceProposal, ...] = ()
    artifacts: dict[str, Any] = Field(default_factory=dict)
    artifact_envelopes: tuple[ArtifactEnvelope, ...] = ()
    usage: RunUsage = Field(default_factory=RunUsage)
    is_final: bool = False

    @model_validator(mode="before")
    @classmethod
    def normalize_failure_contract(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        enriched = dict(raw)
        message = raw.get("error")
        if message and raw.get("error_detail") is None:
            enriched["error_detail"] = AgentError.from_failure(
                str(message),
                source=raw.get("error_source") or "internal",
                stop_reason=raw.get("stop_reason") or "error",
            )
        artifacts = raw.get("artifacts")
        if artifacts and not raw.get("artifact_envelopes"):
            agent = str(raw.get("agent") or "agent")
            task_id = str(raw.get("task_id") or "result")
            enriched["artifact_envelopes"] = (
                ArtifactEnvelope(
                    artifact_id=f"{agent}:{task_id}",
                    kind="agent_result_artifacts",
                    producer=agent,
                    payload=dict(artifacts)
                    if isinstance(artifacts, dict)
                    else {"value": artifacts},
                    metadata={"task_id": task_id},
                ),
            )
        return enriched


__all__ = ["AgentErrorSource", "AgentResult", "AgentStopReason"]
