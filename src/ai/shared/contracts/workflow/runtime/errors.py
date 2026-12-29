"""Stable error contracts for runtime lifecycle violations."""

from __future__ import annotations


class RuntimeErrorCode:
    INVALID_TRANSITION = "runtime.invalid_transition"
    TERMINAL_STATE = "runtime.terminal_state"
    RUN_MISMATCH = "runtime.run_mismatch"


class RuntimeTransitionError(ValueError):
    """Raised when a runtime command violates lifecycle invariants."""

    def __init__(self, message: str, *, code: str = RuntimeErrorCode.INVALID_TRANSITION) -> None:
        super().__init__(message)
        self.code = code


__all__ = ["RuntimeErrorCode", "RuntimeTransitionError"]
