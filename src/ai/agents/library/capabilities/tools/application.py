"""Application facade for `library_agent` encapsulating gateway and scope construction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from ai.agents.library.adapters.gateway.contracts import (
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.capabilities.tools.contracts import (
    LibraryToolRegistry,
    LibraryToolSpec,
    ToolResult,
)
from ai.agents.library.capabilities.tools.registry import build_default_tool_registry


def _coerce_scope_type(raw: Any) -> Literal["auto", "personal", "project"]:
    if raw == "personal":
        return "personal"
    if raw == "project":
        return "project"
    return "auto"


class LibraryApplication:
    """Ring-1 application boundary mediating between `library.workflow` and `library.gateway`."""

    gateway_error: type[Exception] = LibraryGatewayError

    def __init__(
        self,
        *,
        gateway: LibraryGateway,
        tool_registry: LibraryToolRegistry | None = None,
    ) -> None:
        self.gateway = gateway
        self.tool_registry: LibraryToolRegistry = tool_registry or build_default_tool_registry()

    def build_scope(self, state: Mapping[str, Any]) -> LibraryScope:
        """Project workflow state into an immutable `LibraryScope`."""
        return LibraryScope(
            space_id=str(state.get("space_id") or ""),
            user_id=str(state.get("user_id") or ""),
            scope_type=_coerce_scope_type(state.get("scope_type")),
        )

    async def invoke_tool(
        self,
        spec: LibraryToolSpec,
        state: Mapping[str, Any],
        validated_args: Any,
    ) -> ToolResult:
        """Execute a validated library tool specification against the configured gateway."""
        return await spec.handler(self.gateway, self.build_scope(state), validated_args)


__all__ = ["LibraryApplication"]
