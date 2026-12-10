"""Deterministic post-turn memory curator distilling verified turn facts into `SpaceMemory`."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ai.shared.contracts.harness import BlackboardEntry
from ai.shared.contracts.memory import MemoryEntry, SpaceMemory

_NON_KEY_CHARS_RE = re.compile(r"[^a-z0-9_.-]+")


def _normalize_memory_key(raw: str, *, fallback_prefix: str = "fact") -> str:
    cleaned = _NON_KEY_CHARS_RE.sub("_", raw.strip().lower()).strip("_.-")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"{fallback_prefix}_{cleaned}" if cleaned else f"{fallback_prefix}_item"
    return cleaned[:64]


def curate_turn_memories(
    blackboard: Sequence[BlackboardEntry],
    entity_ledger: Sequence[Mapping[str, Any]] = (),
    *,
    max_entries: int = 5,
) -> list[MemoryEntry]:
    """Distill verified `BlackboardEntry` facts and `entity_ledger` items into `MemoryEntry` records."""
    if max_entries <= 0:
        return []

    curated: list[MemoryEntry] = []
    seen_keys: set[str] = set()

    for entry in blackboard:
        if entry.abstained or entry.visibility != "public_safe":
            continue
        text = entry.summary.strip()
        if not text:
            continue
        agent_slug = _normalize_memory_key(entry.producer, fallback_prefix="agent")
        key = _normalize_memory_key(f"{agent_slug}.summary_{entry.round_index}_{entry.entry_id}")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        curated.append(MemoryEntry(key=key, value=text[:500], source="agent"))
        if len(curated) >= max_entries:
            return curated

    for item in entity_ledger:
        if not isinstance(item, Mapping):
            continue
        entity_id = str(item.get("id") or item.get("entity_id") or "").strip()
        label = str(item.get("label") or item.get("title") or item.get("name") or "").strip()
        if not entity_id or not label:
            continue
        key = _normalize_memory_key(f"entity.{entity_id}", fallback_prefix="entity")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        curated.append(MemoryEntry(key=key, value=f"{entity_id}: {label}"[:500], source="agent"))
        if len(curated) >= max_entries:
            return curated

    return curated


async def persist_curated_memories(
    space_memory: SpaceMemory | None,
    *,
    space_id: str,
    blackboard: Sequence[BlackboardEntry],
    entity_ledger: Sequence[Mapping[str, Any]] = (),
    max_entries: int = 5,
) -> list[MemoryEntry]:
    """Curate and persist durable turn facts into `space_memory` for `space_id`."""
    if space_memory is None or not space_id.strip():
        return []
    entries = curate_turn_memories(
        blackboard,
        entity_ledger,
        max_entries=max_entries,
    )
    persisted: list[MemoryEntry] = []
    for entry in entries:
        saved = await space_memory.put(
            space_id,
            key=entry.key,
            value=entry.value,
            source=entry.source,
        )
        persisted.append(saved)
    return persisted


__all__ = ["curate_turn_memories", "persist_curated_memories"]
