"""Deterministic run control signal bus broadcasting emergency halts across agents."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from ai.shared.contracts.run_control import RunCancellationRegistry

ControlSignalKind = Literal["cancel", "budget_exceeded", "timeout", "policy_halt"]


@dataclass(frozen=True)
class ControlSignal:
    """Immutable broadcast event signaling an authoritative run-level halt or interrupt."""

    kind: ControlSignalKind
    reason: str = ""
    source: str = "harness"
    emitted_at: float = field(default_factory=time.monotonic)


ControlSignalListener = Callable[[ControlSignal], None]


class RunControlBus:
    """In-run deterministic broadcast bus notifying subscribers of halt/cancel signals."""

    def __init__(self) -> None:
        self._listeners: list[ControlSignalListener] = []
        self._signals: list[ControlSignal] = []

    @property
    def is_halted(self) -> bool:
        """Return True once at least one halt/cancel control signal has been emitted."""
        return bool(self._signals)

    @property
    def latest_signal(self) -> ControlSignal | None:
        """Return the most recently emitted `ControlSignal`, if any."""
        return self._signals[-1] if self._signals else None

    @property
    def signals(self) -> tuple[ControlSignal, ...]:
        """Return all emitted `ControlSignal` events in emission order."""
        return tuple(self._signals)

    def subscribe(self, listener: ControlSignalListener) -> Callable[[], None]:
        """Register `listener` and return an idempotent unsubscribe callback."""
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsubscribe

    def emit(self, signal: ControlSignal) -> None:
        """Record `signal` and synchronously notify all currently subscribed listeners."""
        self._signals.append(signal)
        for listener in tuple(self._listeners):
            listener(signal)

    async def check_external_cancel(
        self,
        registry: RunCancellationRegistry | None,
        *,
        space_id: str,
        thread_id: str,
    ) -> ControlSignal | None:
        """Poll `registry` for external cancellation and broadcast `cancel` when requested."""
        if self.is_halted:
            return self.latest_signal
        if registry is None:
            return None
        if await registry.is_cancelled(space_id, thread_id):
            signal = ControlSignal(
                kind="cancel",
                reason="external cancellation requested",
                source="cancellation_registry",
            )
            self.emit(signal)
            return signal
        return None


__all__ = [
    "ControlSignal",
    "ControlSignalKind",
    "ControlSignalListener",
    "RunControlBus",
]
