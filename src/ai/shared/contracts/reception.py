"""Immutable request envelope shared by reception and downstream AI layers."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class EnvelopeMessage(BaseModel):
    """A normalized or raw user-facing message preserved in the intake envelope."""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "system"]
    content: str
    sequence: int = Field(..., ge=0)


class EnvelopeSpace(BaseModel):
    """Space scope attached to an inbound AI request."""

    model_config = ConfigDict(frozen=True)

    space_id: str = Field(..., min_length=1)
    space_type: Literal["personal", "project"]
    page_id: str | None = None
    document_ids: tuple[str, ...] = ()


class InputEnvelope(BaseModel):
    """Canonical, audit-friendly input passed from API reception to AI processing."""

    model_config = ConfigDict(frozen=True)
    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION

    request_id: str = Field(..., min_length=1)
    trace_id: str = Field(..., min_length=1)
    conversation_id: str = Field(..., min_length=1)
    received_at: datetime
    channel: Literal["chat", "chat_sync", "resume"]
    stateless: bool
    space: EnvelopeSpace
    raw_messages: tuple[EnvelopeMessage, ...] = Field(..., min_length=1)
    messages: tuple[EnvelopeMessage, ...] = Field(..., min_length=1)
    request_context: dict[str, Any] = Field(default_factory=dict)


__all__ = ["EnvelopeMessage", "EnvelopeSpace", "InputEnvelope"]
