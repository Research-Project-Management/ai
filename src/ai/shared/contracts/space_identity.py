"""Verified space scope context injected from the backend gateway."""

from collections.abc import Mapping
from contextvars import ContextVar, Token
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


def safe_reset_contextvar(var: ContextVar[Any], token: Token[Any]) -> None:
    """Reset `var` cleanly even if an async generator is closed in a different Context."""
    try:
        var.reset(token)
    except ValueError:
        # Starlette/Uvicorn may finalize disconnected SSE async generators across Contexts.
        # The context is already detached; there is no safe reset operation left to perform.
        pass


def validate_canonical_space_id(value: str) -> str:
    """Validate the only accepted scope identifier: the backend Space.id."""
    clean = value.strip()
    if not clean or clean.lower() in {"personal", "me", "user"}:
        raise ValueError("space_id must be the canonical Space.id")
    return clean


class SpaceIdentity(BaseModel):
    """Single canonical Flux Space identity shared by all modules.

    This is the only contract that owns `space_id` and `space_type`. Page and
    document selection belong to request context, not to the Space identity.
    """

    model_config = ConfigDict(frozen=True)

    space_id: str = Field(..., min_length=1)
    space_type: Literal["personal", "project"]
    @field_validator("space_id")
    @classmethod
    def _require_canonical_space_id(cls, value: str) -> str:
        return validate_canonical_space_id(value)


class SpaceContext(SpaceIdentity):
    """Immutable request runtime context carrying one canonical SpaceIdentity."""

    chat_id: str = Field(..., min_length=1)
    page_id: str | None = None
    document_ids: tuple[str, ...] = ()
    delegation_token: SecretStr = SecretStr("")
    trace_id: str = ""

    def to_configurable(self) -> dict[str, Any]:
        """Build JSON-safe LangGraph `configurable` metadata (excludes bearer secrets)."""
        return {
            "thread_id": self.chat_id,
            "space_id": self.space_id,
            "space_type": self.space_type,
            "chat_id": self.chat_id,
            "page_id": self.page_id,
            "document_ids": list(self.document_ids),
            "trace_id": self.trace_id,
        }


# Public name retained for agent entrypoints; all agents use the same identity.
AgentSpaceScope = SpaceIdentity


def resolve_agent_space_scope(
    configurable: Mapping[str, Any], context: Mapping[str, Any]
) -> AgentSpaceScope:
    """Resolve one verified scope, rejecting missing or conflicting sources."""

    values: dict[str, str] = {}
    for field in ("space_id", "space_type"):
        configured = str(configurable.get(field) or "").strip()
        contextual = str(context.get(field) or "").strip()
        if configured and contextual and configured != contextual:
            raise ValueError(f"Conflicting verified {field} values")
        value = configured or contextual
        if not value:
            raise ValueError(f"Verified {field} is required")
        values[field] = value
    return AgentSpaceScope.model_validate(values)


def read_space_identity(values: Mapping[str, Any] | None) -> SpaceIdentity | None:
    """Read a verified SpaceIdentity from a context projection without inference."""
    if not isinstance(values, Mapping):
        return None
    try:
        return SpaceIdentity.model_validate(
            {"space_id": values.get("space_id"), "space_type": values.get("space_type")}
        )
    except ValueError:
        # Prompt and projection renderers must fail closed when a context mapping is incomplete.
        return None


__all__ = [
    "AgentSpaceScope",
    "SpaceIdentity",
    "SpaceContext",
    "resolve_agent_space_scope",
    "read_space_identity",
    "safe_reset_contextvar",
    "validate_canonical_space_id",
]
