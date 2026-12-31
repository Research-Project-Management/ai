"""Unit tests for SpaceMemory, remember_preference tool, and prompt projection."""

from __future__ import annotations

import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from ai.agent_runtime.workflow.events import NullToolEvents
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.registry import ToolRegistry
from ai.orchestrator.tools.memory import remember_preference_tool
from ai.shared.contracts.memory import MemoryEntry
from ai.shared.contracts.tools import SharedToolResult
from ai.shared.persistence.memory import StoreSpaceMemory, memory_to_prompt_dict


def test_memory_entry_rejects_invalid_keys_and_blank_values() -> None:
    with pytest.raises(ValidationError):
        MemoryEntry(key="INVALID KEY!", value="IEEE")
    with pytest.raises(ValidationError):
        MemoryEntry(key="citation_style", value="   ")


@pytest.mark.asyncio
async def test_store_space_memory_crud_isolation_and_cap() -> None:
    memory = StoreSpaceMemory(InMemoryStore(), max_entries=2)

    e1 = await memory.put("space-a", key="Citation_Style", value="IEEE", source="user")
    assert e1.key == "citation_style"
    assert e1.source == "user"
    await memory.put("space-a", key="language", value="Vietnamese", source="agent")

    # Updating an existing key is allowed even at cap
    updated = await memory.put("space-a", key="language", value="English", source="user")
    assert updated.value == "English"

    # Inserting a 3rd distinct key fails loud at cap
    with pytest.raises(ValueError, match="limit"):
        await memory.put("space-a", key="third_key", value="overflow")

    # Space isolation
    assert await memory.list("space-b") == []
    entries_a = await memory.list("space-a")
    assert memory_to_prompt_dict(entries_a) == {
        "language": "English",
        "citation_style": "IEEE",
    }

    assert await memory.delete("space-a", key="citation_style") is True
    assert await memory.delete("space-a", key="citation_style") is False
    assert await memory.clear("space-a") == 1
    assert await memory.list("space-a") == []


@pytest.mark.asyncio
async def test_remember_preference_shared_tool_persists_per_space() -> None:
    memory = StoreSpaceMemory(InMemoryStore())
    tool = remember_preference_tool(memory)
    assert tool.risk_tier == "safe_write"
    reg = ToolRegistry([]).with_tools([tool])

    async def fail_if_called(spec: object, args: object) -> SharedToolResult:
        del args
        raise AssertionError(f"Agent invoke must not be called for shared tool {spec}")

    outcome = await run_tool_batch(
        approved=[
            {
                "tool": "remember_preference",
                "args": {"key": "citation_style", "value": "APA 7th edition"},
            }
        ],
        get_spec=reg.get,
        invoke=fail_if_called,
        failure=lambda t, m: SharedToolResult(tool=t, status="error", error=m),
        gateway_error=RuntimeError,
        events=NullToolEvents(),
        config={"configurable": {"space_id": "space-9", "space_type": "personal"}},
        timeout_seconds=5.0,
        observations=[],
        citations=[],
    )
    assert outcome.observations[0]["status"] == "ok"
    saved = await memory.list("space-9")
    assert len(saved) == 1
    assert saved[0].key == "citation_style"
    assert saved[0].value == "APA 7th edition"
