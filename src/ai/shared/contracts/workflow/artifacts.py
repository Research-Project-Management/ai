"""Artifact contracts for workflow output and agent-specific extensions."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class WorkflowArtifacts(TypedDict, total=False):
    """Stable workflow artifact keys with an explicit extension boundary."""

    schema_version: ContractSchemaVersion
    exported_assets: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    unresolved_questions: list[str]
    verification: dict[str, Any]
    extensions: dict[str, Any]


class ArtifactEnvelope(BaseModel):
    """Versioned artifact form for integrations that need a single artifact."""

    model_config = ConfigDict(frozen=True)

    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    artifact_id: str = Field(..., min_length=1)
    kind: str = Field(..., min_length=1)
    producer: str = Field(..., min_length=1)
    visibility: Literal["internal", "user", "public"] = "internal"
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = ["ArtifactEnvelope", "WorkflowArtifacts"]
