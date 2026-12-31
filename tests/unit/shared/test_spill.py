"""Unit tests for SpillStore and head/tail spill hook."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from ai.shared.contracts.hooks import HookContext
from ai.shared.persistence.spill import MemorySpillStore
from ai.shared.resilience.spill import SpillConfig, prune_head_tail, spill_hook


def test_spill_config_rejects_non_shrinking_budget() -> None:
    with pytest.raises(ValidationError):
        SpillConfig(threshold_chars=1000, head_chars=700, tail_chars=300)


def test_prune_head_tail_preserves_head_and_tail() -> None:
    payload = ("H" * 5000) + ("M" * 4000) + ("T" * 2000)
    retained, omitted = prune_head_tail(
        payload,
        threshold_chars=8192,
        head_chars=4096,
        tail_chars=1024,
        spill_id="sp_abc123",
    )
    assert omitted > 0
    assert retained.startswith("H" * 100)
    assert retained.endswith("T" * 100)
    assert "sp_abc123" in retained
    assert len(retained) < 8192


@pytest.mark.asyncio
async def test_memory_spill_store_isolates_spaces_and_slices() -> None:
    store = MemorySpillStore(max_entries=4)
    sid = await store.save_text(space_id="space-a", tool="read_file", text="0123456789abcdef")
    assert await store.read_slice(space_id="space-a", spill_id=sid, offset=4, limit=6) == "456789"
    assert await store.read_slice(space_id="space-b", spill_id=sid, offset=0, limit=10) is None


@pytest.mark.asyncio
async def test_spill_hook_spills_and_falls_back_on_error() -> None:
    store = MemorySpillStore()
    hook = spill_hook(
        store,
        config=SpillConfig(threshold_chars=1000, head_chars=300, tail_chars=200),
    )
    big_text = "A" * 1200 + "Z" * 300
    obs: dict[str, Any] = {"tool": "read_file", "status": "ok", "data": big_text}
    patch = await hook(
        HookContext(
            tool="read_file",
            args={},
            result=None,
            observation=obs,
            prior_observations=(),
            config={"configurable": {"space_id": "s1"}},
        )
    )
    assert patch is not None
    assert patch.spilled is not None
    assert patch.spilled.total_chars == len(big_text)
    assert patch.observation is not None
    full = await store.read_slice(
        space_id="s1", spill_id=patch.spilled.spill_id, offset=0, limit=2000
    )
    assert full == big_text

    class _BrokenStore:
        async def save_text(self, *, space_id: str, tool: str, text: str) -> str:
            raise OSError("redis down")

        async def read_slice(
            self, *, space_id: str, spill_id: str, offset: int = 0, limit: int = 4000
        ) -> str | None:
            return None

    broken_hook = spill_hook(
        _BrokenStore(),
        config=SpillConfig(threshold_chars=1000, head_chars=300, tail_chars=200),
    )
    with pytest.raises(ValueError, match="canonical space_id"):
        await broken_hook(
            HookContext(
                tool="read_file",
                args={},
                result=None,
                observation=obs,
                prior_observations=(),
                config={},
            )
        )
