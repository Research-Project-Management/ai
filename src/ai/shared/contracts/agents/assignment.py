"""Specialist-agent task assignment contract."""

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class AgentTaskAssignment(BaseModel):
    """Bounded task assignment sent to a registered specialist."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    agent: str = Field(..., min_length=1)
    instruction: str = Field(..., min_length=1)
    task_id: str = ""
    source_ids: tuple[str, ...] = ()
    target_urls: tuple[str, ...] = ()


__all__ = ["AgentTaskAssignment"]
