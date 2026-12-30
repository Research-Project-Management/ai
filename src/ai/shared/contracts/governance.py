"""Serializable governance decisions emitted at orchestration lifecycle seams."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

GovernancePhase = Literal[
    "admission",
    "routing",
    "authorization",
    "execution",
    "control",
    "verification",
    "output",
]
GovernanceStatus = Literal[
    "allow", "defer", "modify", "clarify", "require_approval", "reject", "halt"
]


def _now() -> str:
    return datetime.now(UTC).isoformat()


class GovernanceAuditEvent(BaseModel):
    """Immutable audit record for one governance decision in a run."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(default_factory=lambda: f"gov_{uuid4().hex}")
    run_id: str = Field(default="workflow", min_length=1)
    phase: GovernancePhase
    status: GovernanceStatus
    policy_version: str = Field(default="governance.v1", min_length=1)
    policy_ids: tuple[str, ...] = ()
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    occurred_at: str = Field(default_factory=_now)


__all__ = ["GovernanceAuditEvent", "GovernancePhase", "GovernanceStatus"]
