"""Contracts for execution usage telemetry and active run cancellation."""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class RunUsage(BaseModel):
    """Immutable token and latency accounting for an orchestration run."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    @property
    def cache_hit_ratio(self) -> float:
        """Fraction of input tokens served from provider prompt cache (0.0 to 1.0)."""
        if self.input_tokens <= 0:
            return 0.0
        return round(min(1.0, self.cached_tokens / self.input_tokens), 4)

    @classmethod
    def from_message(cls, message: Any) -> "RunUsage":
        """Extract token usage metadata (including prompt-cache hits) from a LangChain message."""
        meta = getattr(message, "usage_metadata", None)
        if not isinstance(meta, dict):
            return cls()
        input_tokens = max(0, int(meta.get("input_tokens") or 0))
        output_tokens = max(0, int(meta.get("output_tokens") or 0))
        total_tokens = max(0, int(meta.get("total_tokens") or (input_tokens + output_tokens)))
        details = meta.get("input_token_details")
        raw_cached = (
            details.get("cache_read")
            if isinstance(details, dict)
            else meta.get("cached_tokens")
        )
        cached_tokens = max(0, int(raw_cached or 0))
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
        )

    def merge(self, other: "RunUsage") -> "RunUsage":
        """Accumulate token counts across multiple LLM invocations."""
        return RunUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            latency_ms=max(self.latency_ms, other.latency_ms),
        )

    def with_latency(self, latency_ms: float) -> "RunUsage":
        """Return a copy with the measured end-to-end latency in milliseconds."""
        return RunUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            cached_tokens=self.cached_tokens,
            latency_ms=max(0.0, round(latency_ms, 2)),
        )


@runtime_checkable
class RunCancellationRegistry(Protocol):
    """Port interface for signalling cooperative cancellation of active runs."""

    async def clear(self, space_id: str, thread_id: str) -> None:
        """Clear any prior cancellation flag before starting a new run."""
        ...

    async def request_cancel(self, space_id: str, thread_id: str) -> None:
        """Signal that any in-flight run for `(space_id, thread_id)` should abort."""
        ...

    async def is_cancelled(self, space_id: str, thread_id: str) -> bool:
        """Check whether cancellation has been requested for `(space_id, thread_id)`."""
        ...


class ThreadBusyError(Exception):
    """Raised when another run already holds an active lease for `(space_id, thread_id)`."""


class LeaseUnavailableError(RuntimeError):
    """Raised when the distributed lease backend is unreachable and fail-closed is active."""


@runtime_checkable
class ThreadLease(Protocol):
    """Acquired per-thread lease handle released safely on exit."""

    async def release(self) -> None:
        """Idempotently release this lease if still owned."""
        ...

    async def __aenter__(self) -> "ThreadLease": ...

    async def __aexit__(self, *exc_info: Any) -> None: ...


@runtime_checkable
class ThreadLeaseStore(Protocol):
    """Per-thread mutual-exclusion seam preventing concurrent checkpoint overwrites."""

    async def acquire(self, space_id: str, thread_id: str) -> ThreadLease:
        """Acquire an exclusive lease for `(space_id, thread_id)` or raise `ThreadBusyError`."""
        ...
