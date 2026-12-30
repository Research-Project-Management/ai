"""Canonical business context resolved once per AI turn."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.space_identity import SpaceIdentity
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


# Compatibility name for callers that describe the scope as business-owned.
# The contract itself is the shared SpaceIdentity; there is no second Space model.
BusinessScope = SpaceIdentity


class BusinessContext(BaseModel):
    """Single canonical context shared by the orchestration stages.

    ``facts`` contains non-authoritative business facts grouped by their owner.
    ``to_workflow_context`` is the one compatibility adapter while downstream
    stages migrate from the historical flat mapping to typed projections.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: ContractSchemaVersion = CURRENT_CONTRACT_SCHEMA_VERSION
    request: BusinessRequest
    scope: SpaceIdentity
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
            scope=SpaceIdentity(
                space_id=envelope.space.space_id,
                space_type=envelope.space.space_type,
            ),
            page_id=page_id,
            document_ids=envelope.space.document_ids,
            facts=candidates,
        )

    def to_workflow_context(self) -> dict[str, Any]:
        """Project the canonical context into the current workflow seam."""

        return {
            **self.facts,
            "schema_version": self.schema_version,
            "request_id": self.request.request_id,
            "trace_id": self.request.trace_id,
            "chat_id": self.request.chat_id,
            "space_id": self.scope.space_id,
            "space_type": self.scope.space_type,
            "page_id": self.page_id,
            "document_ids": self.document_ids,
        }


__all__ = ["BusinessContext", "BusinessRequest", "BusinessScope", "SpaceIdentity"]
