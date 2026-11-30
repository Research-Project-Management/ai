"""External storage contracts for oversized tool outputs."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class SpillRef(BaseModel):
    """Immutable reference returned to the planner when oversized output is spilled."""

    model_config = ConfigDict(frozen=True)

    spill_id: str = Field(..., min_length=1)
    space_id: str = Field(..., min_length=1)
    tool: str = Field(..., min_length=1)
    total_chars: int = Field(..., ge=1)
    omitted_chars: int = Field(..., ge=1)


class SpillStore(Protocol):
    """Tenant-isolated external storage seam for full tool outputs."""

    async def save_text(
        self,
        *,
        space_id: str,
        tool: str,
        text: str,
    ) -> str:
        """Persist `text` scoped to `space_id` and return an opaque `spill_id`."""
        ...

    async def read_slice(
        self,
        *,
        space_id: str,
        spill_id: str,
        offset: int = 0,
        limit: int = 4000,
    ) -> str | None:
        """Read a character slice from a previously spilled payload, or None if missing/expired."""
        ...
