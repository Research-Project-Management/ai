"""Tool contracts shared by the orchestrator and specialist execution units."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

ToolScope = Literal["shared", "agent", "system"]


@dataclass(frozen=True)
class SharedToolResult:
    """Normalized result contract returned by a common tool implementation."""

    tool: str
    status: str = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[Any, ...] = ()


@dataclass(frozen=True)
class SharedToolSpec:
    """Common-tool interface consumed by the generic execution primitive."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel, RunnableConfig], Awaitable[SharedToolResult]]
    risk_tier: str = "read"
    idempotent: bool = True
    scope: ToolScope = "shared"
    owner: str | None = None
    confirmation_formatter: Callable[[dict[str, Any]], str] | None = None

    def format_confirmation(self, args: dict[str, Any]) -> str:
        if self.confirmation_formatter is not None:
            return self.confirmation_formatter(args)
        return f"Run `{self.name}` with {args}"

    def build_confirmation(
        self,
        *,
        interrupt_id: str,
        validated_args: dict[str, Any],
        known_titles: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        del known_titles
        return {
            "id": interrupt_id,
            "tool": self.name,
            "description": self.format_confirmation(validated_args),
            "args": validated_args,
            "allowed_decisions": ["approve", "reject"],
        }


__all__ = ["SharedToolResult", "SharedToolSpec", "ToolScope"]
