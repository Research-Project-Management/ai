"""Canonical Flux Space identity and request context contracts."""

from collections.abc import Mapping
from contextvars import ContextVar, Token
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SecretStr, field_validator


def safe_reset_contextvar(var: ContextVar[Any], token: Token[Any]) -> None:
    """Reset a context variable when the async execution context still owns it."""
    try:
        var.reset(token)
    except ValueError:
        # The async generator may be finalized in a detached context; reset is no longer valid.
        pass


def validate_canonical_space_id(value: str) -> str:
    """Validate the only accepted identifier: the backend Space.id."""
    clean = value.strip()
    if not clean or clean.lower() in {"personal", "me", "user"}:
        raise ValueError("space_id must be the canonical Space.id")
    return clean


# All public FastAPI parameters use the same canonical identity boundary as
# JSON request models; routes must not implement a second validation policy.
CanonicalSpaceId = Annotated[str, BeforeValidator(validate_canonical_space_id)]


class SpaceIdentity(BaseModel):
    """Single canonical Flux Space identity shared by all modules."""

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
        """Build JSON-safe LangGraph configurable metadata."""
        return {
            "thread_id": self.chat_id,
            "space_id": self.space_id,
            "space_type": self.space_type,
            "chat_id": self.chat_id,
            "page_id": self.page_id,
            "document_ids": list(self.document_ids),
            "trace_id": self.trace_id,
        }


def resolve_agent_space(
    configurable: Mapping[str, Any], context: Mapping[str, Any]
) -> SpaceIdentity:
    """Resolve one verified Space identity, rejecting missing or conflicting sources."""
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
    return SpaceIdentity.model_validate(values)


def read_space_identity(values: Mapping[str, Any] | None) -> SpaceIdentity | None:
    """Read a verified SpaceIdentity from a context projection without inference."""
    if not isinstance(values, Mapping):
        return None
    try:
        return SpaceIdentity.model_validate(
            {"space_id": values.get("space_id"), "space_type": values.get("space_type")}
        )
    except ValueError:
        # Projection renderers fail closed when the mapping is incomplete or invalid.
        return None


__all__ = [
    "SpaceContext",
    "SpaceIdentity",
    "CanonicalSpaceId",
    "read_space_identity",
    "resolve_agent_space",
    "safe_reset_contextvar",
    "validate_canonical_space_id",
]
