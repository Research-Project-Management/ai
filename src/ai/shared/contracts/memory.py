"""Cross-session workspace memory contracts."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
MemorySource = Literal["user", "agent"]


class MemoryEntry(BaseModel):
    """Validated workspace preference entry persisted across sessions."""

    model_config = ConfigDict(frozen=True)

    key: str = Field(..., min_length=2, max_length=64)
    value: str = Field(..., min_length=1, max_length=500)
    source: MemorySource = "agent"
    updated_at: str = ""

    @field_validator("key")
    @classmethod
    def _validate_key(cls, raw: str) -> str:
        clean = raw.strip().lower()
        if not _KEY_RE.match(clean):
            raise ValueError("Memory key must match ^[a-z][a-z0-9_.-]{1,63}$")
        return clean

    @field_validator("value")
    @classmethod
    def _validate_value(cls, raw: str) -> str:
        clean = raw.strip()
        if not clean:
            raise ValueError("Memory value must not be empty")
        return clean


@runtime_checkable
class SpaceMemory(Protocol):
    """Per-space long-term preference store seam."""

    async def list(self, space_id: str, *, limit: int = 20) -> list[MemoryEntry]:
        """List stored memory entries for `space_id`, newest first."""
        ...

    async def put(
        self,
        space_id: str,
        *,
        key: str,
        value: str,
        source: MemorySource = "agent",
    ) -> MemoryEntry:
        """Create or update a validated preference entry for `space_id`."""
        ...

    async def delete(self, space_id: str, *, key: str) -> bool:
        """Delete `key` from `space_id`; return True when an entry was removed."""
        ...

    async def clear(self, space_id: str) -> int:
        """Remove all memory entries for `space_id` and return the count deleted."""
        ...


def memory_to_prompt_dict(entries: Sequence[MemoryEntry]) -> dict[str, str]:
    """Project validated MemoryEntries into a compact `{key: value}` dict for system prompts."""
    return {entry.key: entry.value for entry in entries}


__all__ = [
    "MemoryEntry",
    "MemorySource",
    "SpaceMemory",
    "memory_to_prompt_dict",
]
