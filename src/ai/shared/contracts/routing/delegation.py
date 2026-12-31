"""Bounded delegation contracts shared across orchestrator and routing boundaries."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.contracts.routing.topology import ExecutionTopology
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)

DelegationTopology = ExecutionTopology


class DelegationRequest(BaseModel):
    """Structured follow-up proposal emitted through an agent handoff."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    request_id: str = Field(..., min_length=1)
    source_agent: str = Field(..., min_length=1)
    target_agent: str = Field(..., min_length=1)
    objective: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    parent_task_id: str = Field(..., min_length=1)
    read_scopes: tuple[str, ...] = ()
    write_scopes: tuple[str, ...] = ()
    priority: int = Field(default=50, ge=0, le=100)
    required: bool = False


class DelegationTask(BaseModel):
    """Bounded unit of work assigned to one business department."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    task_id: str = Field(..., min_length=1)
    department: str = Field(..., min_length=1)
    instruction: str = Field(..., min_length=1)
    depends_on: tuple[str, ...] = ()
    read_scopes: tuple[str, ...] = ()
    write_scopes: tuple[str, ...] = ()
    max_steps: int = Field(default=8, ge=1, le=100)


class DelegationPlan(BaseModel):
    """Immutable execution plan for bounded orchestration."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    objective: str = Field(..., min_length=1)
    tasks: tuple[DelegationTask, ...] = Field(..., min_length=1)
    topology: DelegationTopology = "single"
    completion_criteria: tuple[str, ...] = Field(..., min_length=1)
    max_cost_usd: float | None = Field(default=None, ge=0)
    max_latency_seconds: float | None = Field(default=None, gt=0)
    risk_level: Literal["read", "propose", "write", "destructive"] = "read"
    requires_approval: bool = False

    @model_validator(mode="after")
    def validate_dependencies(self) -> "DelegationPlan":
        task_ids = {task.task_id for task in self.tasks}
        missing = {
            dependency
            for task in self.tasks
            for dependency in task.depends_on
            if dependency not in task_ids
        }
        if missing:
            raise ValueError(f"unknown delegation dependencies: {sorted(missing)}")
        return self


__all__ = [
    "DelegationPlan",
    "DelegationRequest",
    "DelegationTask",
    "DelegationTopology",
]
