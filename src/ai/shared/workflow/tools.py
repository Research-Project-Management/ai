"""Shared cross-agent tools merged into specialist registries."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from ai.shared.contracts.spill import SpillStore


@dataclass(frozen=True)
class SharedToolResult:
    """Normalized result returned by a shared tool."""

    tool: str
    status: str = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[Any, ...] = ()


@dataclass(frozen=True)
class SharedToolSpec:
    """Agent-independent read-only tool spec usable by any specialist."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel, RunnableConfig], Awaitable[SharedToolResult]]
    risk_tier: str = "read"
    idempotent: bool = True

    def format_confirmation(self, args: dict[str, Any]) -> str:
        return f"Run `{self.name}` with {args}"


class ReadSpillArgs(BaseModel):
    """Arguments for reading a character slice from a spilled tool output."""

    spill_id: str = Field(..., min_length=1, description="Spill ID from the spill notice.")
    offset: int = Field(default=0, ge=0, description="Zero-based character offset.")
    limit: int = Field(
        default=4000,
        ge=1,
        le=8000,
        description="Maximum number of characters to return (1..8000).",
    )


def read_spill_tool(store: SpillStore) -> SharedToolSpec:
    """Build the space-isolated `read_spill` tool backed by `store`."""

    async def _handle(raw_args: BaseModel, config: RunnableConfig) -> SharedToolResult:
        args = ReadSpillArgs.model_validate(raw_args.model_dump())
        space_id = str((config.get("configurable") or {}).get("space_id") or "").strip()
        if not space_id:
            return SharedToolResult(
                tool="read_spill",
                status="error",
                error="Missing space_id in run configuration.",
            )
        chunk = await store.read_slice(
            space_id=space_id,
            spill_id=args.spill_id,
            offset=args.offset,
            limit=args.limit + 1,
        )
        if chunk is None:
            return SharedToolResult(
                tool="read_spill",
                status="error",
                error=f"Spill '{args.spill_id}' was not found or has expired.",
            )
        has_more = len(chunk) > args.limit
        content = chunk[: args.limit]
        return SharedToolResult(
            tool="read_spill",
            status="ok",
            data={
                "spill_id": args.spill_id,
                "offset": args.offset,
                "returned_chars": len(content),
                "has_more": has_more,
                "content": content,
            },
        )

    return SharedToolSpec(
        name="read_spill",
        description=(
            "Read a character window from a previously spilled tool output using its spill_id, "
            "offset, and limit."
        ),
        args_schema=ReadSpillArgs,
        handler=_handle,
    )
