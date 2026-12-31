"""Unit tests for deterministic post-turn long-term memory curator."""

from __future__ import annotations

import pytest

from ai.orchestrator.context.memory import (
    curate_turn_memories,
    persist_curated_memories,
)
from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.memory import MemoryEntry, MemorySource


class _StubSpaceMemory:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], MemoryEntry] = {}

    async def list(self, space_id: str, *, limit: int = 20) -> list[MemoryEntry]:
        out = [v for (sid, _), v in self.items.items() if sid == space_id]
        return out[:limit]

    async def put(
        self,
        space_id: str,
        *,
        key: str,
        value: str,
        source: MemorySource = "agent",
    ) -> MemoryEntry:
        entry = MemoryEntry(key=key, value=value, source=source)
        self.items[(space_id, entry.key)] = entry
        return entry


def test_curate_turn_memories_filters_private_and_bounds_entries() -> None:
    entries = [
        BlackboardEntry(
            entry_id="e1",
            producer="rag_agent",
            round_index=1,
            visibility="public_safe",
            summary="Latency dropped 40% after caching.",
        ),
        BlackboardEntry(
            entry_id="e2",
            producer="editor_agent",
            round_index=1,
            visibility="space_private",
            summary="Private draft text should not be curated.",
        ),
        BlackboardEntry(
            entry_id="e3",
            producer="web_search_agent",
            round_index=1,
            visibility="public_safe",
            summary="Abstained entry should be skipped.",
            abstained=True,
        ),
    ]
    ledger = [{"id": "doc-1", "title": "Architecture Spec"}]

    curated = curate_turn_memories(entries, ledger, max_entries=3)
    assert len(curated) == 2
    assert curated[0].value == "Latency dropped 40% after caching."
    assert curated[1].key == "entity.doc-1"
    assert curated[1].value == "doc-1: Architecture Spec"


@pytest.mark.asyncio
async def test_persist_curated_memories_writes_to_space_memory() -> None:
    store = _StubSpaceMemory()
    entries = [
        BlackboardEntry(
            entry_id="e1",
            producer="web_search_agent",
            round_index=1,
            visibility="public_safe",
            summary="Benchmark baseline is 28ms.",
        )
    ]

    assert await persist_curated_memories(None, space_id="sp-1", blackboard=entries) == []
    assert await persist_curated_memories(store, space_id="  ", blackboard=entries) == []

    saved = await persist_curated_memories(store, space_id="sp-1", blackboard=entries)
    assert len(saved) == 1
    assert saved[0].value == "Benchmark baseline is 28ms."
    listed = await store.list("sp-1")
    assert listed == saved
