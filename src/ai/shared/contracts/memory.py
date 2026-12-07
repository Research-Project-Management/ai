"""Cross-session workspace memory contracts and abstract BaseStore adapter."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Final, Literal, Protocol, runtime_checkable

from langgraph.store.base import BaseStore
from pydantic import BaseModel, ConfigDict, Field, field_validator

_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_PREFS_CATEGORY = "prefs"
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


def _namespace(space_id: str) -> tuple[str, str, str]:
    clean = space_id.strip()
    if not clean:
        raise ValueError("space_id must not be empty")
    return ("spaces", clean, _PREFS_CATEGORY)


def _entry_from_item(key: str, raw: Any) -> MemoryEntry | None:
    if isinstance(raw, dict):
        raw_val = raw.get("value")
        val_str = str(raw_val).strip() if raw_val is not None else ""
        if not val_str:
            val_str = ", ".join(f"{k}={v}" for k, v in raw.items() if v is not None)[:500]
        raw_src = raw.get("source")
        src: MemorySource = "user" if raw_src == "user" else "agent"
        updated_at = str(raw.get("updated_at") or "")
    else:
        val_str = str(raw or "").strip()[:500]
        src = "agent"
        updated_at = ""

    if not val_str:
        return None
    try:
        return MemoryEntry(key=key, value=val_str[:500], source=src, updated_at=updated_at)
    except ValueError:
        # Skip malformed legacy store entries rather than failing workspace prompt load.
        return None


class StoreSpaceMemory:
    """Adapter implementing `SpaceMemory` over LangGraph's abstract `BaseStore`."""

    def __init__(self, store: BaseStore, *, max_entries: int = 32) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._store = store
        self._max_entries = max_entries

    async def list(self, space_id: str, *, limit: int = 20) -> list[MemoryEntry]:
        ns = _namespace(space_id)
        bounded = max(1, min(limit, self._max_entries))
        items = await self._store.asearch(ns, limit=bounded)
        entries: list[MemoryEntry] = []
        for item in items:
            parsed = _entry_from_item(item.key, item.value)
            if parsed is not None:
                entries.append(parsed)
        entries.sort(key=lambda e: e.updated_at, reverse=True)
        return entries

    async def put(
        self,
        space_id: str,
        *,
        key: str,
        value: str,
        source: MemorySource = "agent",
    ) -> MemoryEntry:
        ns = _namespace(space_id)
        entry = MemoryEntry(
            key=key,
            value=value,
            source=source,
            updated_at=datetime.now(UTC).isoformat(),
        )
        existing = await self._store.aget(ns, entry.key)
        if existing is None:
            current = await self._store.asearch(ns, limit=self._max_entries + 1)
            if len(current) >= self._max_entries:
                raise ValueError(
                    f"Workspace memory limit ({self._max_entries}) reached; delete an entry first."
                )

        await self._store.aput(ns, entry.key, entry.model_dump())
        return entry

    async def delete(self, space_id: str, *, key: str) -> bool:
        ns = _namespace(space_id)
        clean_key = key.strip().lower()
        existing = await self._store.aget(ns, clean_key)
        if existing is None:
            return False
        await self._store.adelete(ns, clean_key)
        return True

    async def clear(self, space_id: str) -> int:
        ns = _namespace(space_id)
        items = await self._store.asearch(ns, limit=self._max_entries * 2)
        for item in items:
            await self._store.adelete(ns, item.key)
        return len(items)


__all__ = [
    "MemoryEntry",
    "MemorySource",
    "SpaceMemory",
    "StoreSpaceMemory",
    "memory_to_prompt_dict",
]
