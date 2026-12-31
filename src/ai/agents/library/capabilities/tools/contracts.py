"""Command and Registry contracts for `library_agent` tools."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.agent_runtime.workflow.registry import ToolRegistry
from ai.agents.library.adapters.gateway.contracts import LibraryGateway, LibraryScope
from ai.shared.contracts.citation import CitationItem

RiskTier = Literal["read", "safe_write", "destructive"]


class ToolResult(BaseModel):
    """Normalized execution output returned by every Library tool."""

    model_config = ConfigDict(frozen=True)

    tool: str
    status: Literal["ok", "error", "rejected"] = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[CitationItem, ...] = ()


ToolHandler = Callable[[LibraryGateway, LibraryScope, Any], Awaitable[ToolResult]]
ConfirmationBuilder = Callable[[dict[str, Any], dict[str, str]], tuple[str, dict[str, Any]]]


class LibraryToolSpec(BaseModel):
    """Declarative specification for one intent-oriented Library tool."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    args_schema: type[BaseModel]
    risk_tier: RiskTier
    idempotent: bool
    handler: ToolHandler
    describe_confirmation: ConfirmationBuilder | None = None

    def build_confirmation(
        self,
        *,
        interrupt_id: str,
        validated_args: dict[str, Any],
        known_titles: dict[str, str],
    ) -> dict[str, Any]:
        """Build a human-readable confirmation payload for this tool."""
        if self.describe_confirmation is not None:
            description, display_args = self.describe_confirmation(validated_args, known_titles)
        else:
            description = f"Confirm executing library action `{self.name}`"
            display_args = validated_args
        return {
            "id": interrupt_id,
            "tool": self.name,
            "description": description,
            "args": display_args,
            "allowed_decisions": ["approve", "reject"],
        }


class LibraryToolRegistry(ToolRegistry[LibraryToolSpec]):
    """Registry of library tools used for planner formatting and policy gates."""

    label = "library"
