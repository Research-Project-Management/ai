"""Canonical business context resolved once per AI turn."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.identity.space import SpaceIdentity
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.versioning import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    ContractSchemaVersion,
)


class BusinessRequest(BaseModel):
    """Transport metadata owned by API reception."""

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(..., min_length=1)
    trace_id: str = Field(..., min_length=1)
    chat_id: str = Field(..., min_length=1)
    channel: Literal["chat", "chat_sync", "resume"]
    stateless: bool
    received_at: datetime


class BusinessContext(BaseModel):
    """Single canonical context shared by the orchestration stages.

    ``facts`` contains non-authoritative business facts grouped by their owner.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    request: BusinessRequest
    space: SpaceIdentity
    page_id: str | None = None
    document_ids: tuple[str, ...] = ()
    facts: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def resolve(
        cls,
        envelope: InputEnvelope,
        *,
        existing: Mapping[str, Any] | None = None,
    ) -> BusinessContext:
        """Resolve one context with envelope authority and no scope fallback."""

        candidates = {
            **dict(existing or {}),
            **dict(envelope.request_context),
        }
        candidates.pop("request_id", None)
        candidates.pop("trace_id", None)
        candidates.pop("chat_id", None)
        candidates.pop("space_id", None)
        candidates.pop("space_type", None)

        page_id = envelope.space.page_id or candidates.pop("page_id", None)
        candidates.pop("document_ids", None)

        return cls(
            request=BusinessRequest(
                request_id=envelope.request_id,
                trace_id=envelope.trace_id,
                chat_id=envelope.conversation_id,
                channel=envelope.channel,
                stateless=envelope.stateless,
                received_at=envelope.received_at,
            ),
            space=SpaceIdentity(
                space_id=envelope.space.space_id,
                space_type=envelope.space.space_type,
            ),
            page_id=page_id,
            document_ids=envelope.space.document_ids,
            facts=candidates,
        )

    def to_context(self) -> dict[str, Any]:
        """Project the canonical context into the workflow context contract."""

        return {
            **self.facts,
            "schema_version": self.schema_version,
            "request_id": self.request.request_id,
            "trace_id": self.request.trace_id,
            "chat_id": self.request.chat_id,
            "space_id": self.space.space_id,
            "space_type": self.space.space_type,
            "page_id": self.page_id,
            "document_ids": self.document_ids,
        }


__all__ = ["BusinessContext", "BusinessRequest", "SpaceIdentity"]
