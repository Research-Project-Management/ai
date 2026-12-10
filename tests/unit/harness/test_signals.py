"""Unit tests for deterministic harness run control signal broadcast bus."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.harness.governance.signals import ControlSignal, RunControlBus


class _StubCancellationRegistry:
    def __init__(self, *, cancelled: bool = False) -> None:
        self._cancelled = cancelled

    async def clear(self, space_id: str, thread_id: str) -> None:
        del space_id, thread_id
        self._cancelled = False

    async def request_cancel(self, space_id: str, thread_id: str) -> None:
        del space_id, thread_id
        self._cancelled = True

    async def is_cancelled(self, space_id: str, thread_id: str) -> bool:
        del space_id, thread_id
        return self._cancelled


def test_run_control_bus_broadcasts_and_unsubscribes_idempotently() -> None:
    bus = RunControlBus()
    assert bus.is_halted is False
    assert bus.latest_signal is None
    assert bus.signals == ()

    seen_a: list[ControlSignal] = []
    seen_b: list[ControlSignal] = []

    unsub_a = bus.subscribe(seen_a.append)
    bus.subscribe(seen_b.append)

    sig1 = ControlSignal(kind="budget_exceeded", reason="token ceiling hit", source="budget")
    bus.emit(sig1)

    assert bus.is_halted is True
    assert bus.latest_signal == sig1
    assert bus.signals == (sig1,)
    assert seen_a == [sig1]
    assert seen_b == [sig1]

    unsub_a()
    unsub_a()  # idempotent

    sig2 = ControlSignal(kind="timeout", reason="wall clock exceeded", source="governor")
    bus.emit(sig2)

    assert bus.latest_signal == sig2
    assert bus.signals == (sig1, sig2)
    assert seen_a == [sig1]
    assert seen_b == [sig1, sig2]


@pytest.mark.asyncio
async def test_run_control_bus_checks_external_cancellation_registry() -> None:
    bus = RunControlBus()
    registry = _StubCancellationRegistry(cancelled=False)

    assert await bus.check_external_cancel(None, space_id="sp-1", thread_id="th-1") is None
    assert await bus.check_external_cancel(registry, space_id="sp-1", thread_id="th-1") is None
    assert bus.is_halted is False

    await registry.request_cancel("sp-1", "th-1")
    emitted = await bus.check_external_cancel(registry, space_id="sp-1", thread_id="th-1")
    assert emitted is not None
    assert emitted.kind == "cancel"
    assert emitted.source == "cancellation_registry"
    assert bus.is_halted is True

    # Sticky latch returns latest signal without emitting duplicates.
    again = await bus.check_external_cancel(registry, space_id="sp-1", thread_id="th-1")
    assert again == emitted
    assert len(bus.signals) == 1


def test_harness_evaluates_halt_signal_by_governor_profile() -> None:
    harness = MultiAgentHarness()
    full_cfg: RunnableConfig = {"configurable": {"harness_profile": "full"}}
    no_gov_cfg: RunnableConfig = {"configurable": {"harness_profile": "without_governor"}}

    bus = harness.create_control_bus()
    assert harness.evaluate_halt_signal(None, config=full_cfg) is None
    assert harness.evaluate_halt_signal(bus, config=full_cfg) is None

    sig = ControlSignal(kind="policy_halt", reason="manual stop")
    bus.emit(sig)

    assert harness.evaluate_halt_signal(bus, config=full_cfg) == sig
    assert harness.evaluate_halt_signal(bus, config=no_gov_cfg) is None
