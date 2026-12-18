"""Contract describing the context a workflow needs for the current task."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class ContextPlan(BaseModel):
    """Bounded, auditable context requirements proposed for one workflow turn."""

    model_config = ConfigDict(frozen=True)

    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    required_keys: tuple[str, ...] = ()
    optional_keys: tuple[str, ...] = ()
    agent_keys: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    memory_scopes: tuple[str, ...] = ()
    max_context_chars: int = Field(default=12_000, ge=1_000, le=24_000)
    confidence: float = Field(default=0.0, ge=0, le=1)
    rationale: str = ""
    evidence: tuple[str, ...] = ()

    def prompt_payload(self) -> dict[str, Any]:
        """Return a compact representation safe for telemetry and downstream policy."""

        return self.model_dump(mode="json")


__all__ = ["ContextPlan"]
