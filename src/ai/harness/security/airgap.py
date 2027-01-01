"""Scope authorization boundaries, external web scope detection, and Air-Gap context scrubbing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from ai.shared.contracts.agents.registry import AgentName, AgentRegistry

_PRIVATE_CONTEXT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "file_content",
        "selection",
        "user_selection",
        "cursor_context",
        "context_before",
        "context_after",
        "document_structure",
        "document_structure_summary",
        "compile_errors",
        "reader_context",
        "documents",
        "attached_sources",
        "active_file_id",
        "active_file_path",
        "document_ids",
        "space_memory",
        "experiments",
    }
)
_ALWAYS_AUTH_REQUIRED_AGENTS: Final[frozenset[str]] = frozenset(
    {AgentName.PROJECT, AgentName.LIBRARY, AgentName.EXPERIMENT}
)
_EXTERNAL_SCOPE_COLLECTION_KEYS: Final[tuple[str, ...]] = (
    "allowed_domains",
    "include_domains",
    "target_urls",
    "urls",
    "external_sources",
    "client_sources",
)


def has_inlined_file_content(request_context: Mapping[str, Any] | None) -> bool:
    """Return True when active request context carries inlined editor file content."""
    if not isinstance(request_context, Mapping):
        return False
    raw = request_context.get("file_content")
    return isinstance(raw, str) and bool(raw.strip())


def unauthorized_agents(
    request_context: Mapping[str, Any] | None,
    *,
    has_delegation_token: bool,
) -> frozenset[str]:
    """Return specialist identifiers unavailable when no user delegation token is bound."""
    if has_delegation_token:
        return frozenset()
    if has_inlined_file_content(request_context):
        return _ALWAYS_AUTH_REQUIRED_AGENTS
    return _ALWAYS_AUTH_REQUIRED_AGENTS | {AgentName.EDITOR}


def filter_authorized_registry(
    registry: AgentRegistry,
    request_context: Mapping[str, Any] | None,
    *,
    has_delegation_token: bool,
    enabled: bool = True,
) -> AgentRegistry:
    """Pre-filter `AgentRegistry` before LLM planning so unauthorized agents are never planned."""
    if not enabled or has_delegation_token or registry.is_empty:
        return registry
    return registry.without(
        unauthorized_agents(request_context, has_delegation_token=has_delegation_token)
    )


def has_external_web_scope(request_context: Mapping[str, Any] | None) -> bool:
    """Return True when the user explicitly enabled web search or external fetch scope."""
    if not isinstance(request_context, Mapping):
        return False
    for key in _EXTERNAL_SCOPE_COLLECTION_KEYS:
        val = request_context.get(key)
        if isinstance(val, list | tuple | set) and len(val) > 0:
            return True
    return str(request_context.get("search_mode") or "").strip().lower() in {
        "web",
        "scholar",
        "hybrid",
    }


def scrub_airgap_context(
    raw_context: Mapping[str, Any] | None,
    *,
    target_is_air_gapped: bool,
    enabled: bool = True,
) -> tuple[dict[str, Any], int]:
    """Strip private space payloads before air-gapped external calls; return `(ctx, scrubbed_count)`."""
    if not isinstance(raw_context, Mapping):
        return {}, 0
    if not enabled or not target_is_air_gapped:
        return dict(raw_context), 0
    cleaned: dict[str, Any] = {}
    scrubbed = 0
    for key, val in raw_context.items():
        if key in _PRIVATE_CONTEXT_KEYS:
            scrubbed += 1
        else:
            cleaned[key] = val
    return cleaned, scrubbed


__all__ = [
    "filter_authorized_registry",
    "has_external_web_scope",
    "has_inlined_file_content",
    "scrub_airgap_context",
    "unauthorized_agents",
]
