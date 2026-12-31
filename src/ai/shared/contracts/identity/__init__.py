"""Canonical identity contracts."""

from ai.shared.contracts.identity.space import (
    SpaceContext,
    SpaceIdentity,
    read_space_identity,
    resolve_agent_space,
    safe_reset_contextvar,
    validate_canonical_space_id,
)

__all__ = [
    "SpaceContext",
    "SpaceIdentity",
    "read_space_identity",
    "resolve_agent_space",
    "safe_reset_contextvar",
    "validate_canonical_space_id",
]
