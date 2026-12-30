"""Runtime signal seam used by Governance control.

The signal bus implementation remains owned by ``harness`` because it is
shared runtime infrastructure. This module exposes the canonical Governance
control import without duplicating the bus implementation.
"""

from ai.harness.governance.signals import (
    ControlSignal,
    ControlSignalKind,
    ControlSignalListener,
    RunControlBus,
)

__all__ = ["ControlSignal", "ControlSignalKind", "ControlSignalListener", "RunControlBus"]
