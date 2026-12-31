"""Unit tests for shared tools (`read_spill`), ToolRegistry merge, and space isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel

from ai.agent_runtime.workflow.events import NullToolEvents
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.registry import ToolRegistry
from ai.orchestrator.tools.spill import read_spill_tool
from ai.shared.persistence.spill import MemorySpillStore


class _EmptyArgs(BaseModel):
    pass


@dataclass
class _LocalSpec:
    name: str
    description: str = "local"
    risk_tier: str = "read"
    idempotent: bool = True
    args_schema: type[BaseModel] = _EmptyArgs


@dataclass
class _DummyRes:
    tool: str
    status: str = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[Any, ...] = ()


def test_registry_with_tools_merges_and_lets_local_shadow() -> None:
    store = MemorySpillStore()
    read_spill = read_spill_tool(store)

    local_reg = ToolRegistry([_LocalSpec(name="search")])
    merged = local_reg.with_tools([read_spill])
    assert merged.names == frozenset({"search", "read_spill"})

    shadowing = ToolRegistry([_LocalSpec(name="read_spill", description="custom local")])
    merged_shadow = shadowing.with_tools([read_spill])
    assert merged_shadow.get("read_spill") is shadowing.get("read_spill")


@pytest.mark.asyncio
async def test_read_spill_executes_via_run_tool_batch_with_space_isolation() -> None:
    store = MemorySpillStore()
    sid = await store.save_text(space_id="space-1", tool="read_file", text="0123456789ABCDEF")
    read_spill = read_spill_tool(store)
    reg = ToolRegistry([_LocalSpec(name="local_only")]).with_tools([read_spill])

    async def fail_if_called(spec: Any, args: BaseModel) -> _DummyRes:
        raise AssertionError(f"Agent invoke must not be called for shared tool {spec.name}")

    ok_outcome = await run_tool_batch(
        approved=[{"tool": "read_spill", "args": {"spill_id": sid, "offset": 4, "limit": 6}}],
        get_spec=reg.get,
        invoke=fail_if_called,
        failure=lambda t, m: _DummyRes(tool=t, status="error", error=m),
        gateway_error=RuntimeError,
        events=NullToolEvents(),
        config={"configurable": {"space_id": "space-1", "space_type": "project"}},
        timeout_seconds=5.0,
        observations=[],
        citations=[],
    )
    assert ok_outcome.observations[0]["status"] == "ok"
    assert ok_outcome.observations[0]["data"]["content"] == "456789"
    assert ok_outcome.observations[0]["data"]["has_more"] is True

    denied_outcome = await run_tool_batch(
        approved=[{"tool": "read_spill", "args": {"spill_id": sid, "offset": 0, "limit": 10}}],
        get_spec=reg.get,
        invoke=fail_if_called,
        failure=lambda t, m: _DummyRes(tool=t, status="error", error=m),
        gateway_error=RuntimeError,
        events=NullToolEvents(),
        config={"configurable": {"space_id": "space-2", "space_type": "project"}},
        timeout_seconds=5.0,
        observations=[],
        citations=[],
    )
    assert denied_outcome.observations[0]["status"] == "error"
    assert "not found" in denied_outcome.observations[0]["error"]
