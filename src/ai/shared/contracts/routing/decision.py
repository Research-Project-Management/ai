"""Structured route-selection contract emitted by selector and planner stages."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.routing.topology import ExecutionTopology
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class RouteDecision(BaseModel):
    """Structured decision selecting answer or agent execution."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    mode: Literal["answer", "agent"] = "answer"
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
    status: Literal["ready", "blocked"] = "ready"
    response_tier: Literal["fast", "standard"] = "standard"
    targets: tuple[AgentTaskAssignment, ...] = ()
    needs_followup: bool = False
    planned_stages: tuple[tuple[str, ...], ...] = ()
    plan_summary: str = ""
    reasoning: str = ""
    risk_level: Literal["read", "propose", "write", "destructive"] = "read"
    requires_approval: bool = False


__all__ = ["RouteDecision"]
