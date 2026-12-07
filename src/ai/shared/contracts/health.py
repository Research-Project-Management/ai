"""Infrastructure health check contracts and concurrent probe evaluator."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class ComponentStatus(BaseModel):
    """Immutable health report for a single dependency or subsystem."""

    model_config = ConfigDict(frozen=True)

    name: str
    status: Literal["ok", "degraded", "disabled"]
    required: bool = True
    latency_ms: float | None = None
    detail: str = ""


@runtime_checkable
class HealthProbe(Protocol):
    """Port interface for deep readiness/health checks."""

    @property
    def name(self) -> str:
        """Identifier returned in HealthResponse.components."""
        ...

    @property
    def required(self) -> bool:
        """Whether a degraded status marks overall service health as degraded."""
        ...

    async def check(self) -> ComponentStatus:
        """Execute the probe and return its status."""
        ...


async def _run_probe(probe: HealthProbe, timeout_seconds: float) -> ComponentStatus:
    start = time.perf_counter()
    try:
        return await asyncio.wait_for(probe.check(), timeout=timeout_seconds)
    except TimeoutError:
        # Probe timed out; report degraded component status without raising.
        return ComponentStatus(
            name=probe.name,
            status="degraded",
            required=probe.required,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            detail=f"probe timed out after {timeout_seconds}s",
        )
    except (OSError, RuntimeError, ValueError, LookupError) as exc:
        # Report transport or runtime probe errors as degraded component status.
        return ComponentStatus(
            name=probe.name,
            status="degraded",
            required=probe.required,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            detail=str(exc) or type(exc).__name__,
        )


async def evaluate_health(
    probes: Sequence[HealthProbe],
    *,
    timeout_seconds: float = 2.0,
) -> tuple[Literal["ok", "degraded"], list[ComponentStatus]]:
    """Run all probes concurrently and derive overall readiness status."""
    if not probes:
        return "ok", []

    results = list(await asyncio.gather(*(_run_probe(probe, timeout_seconds) for probe in probes)))
    overall: Literal["ok", "degraded"] = (
        "degraded" if any(item.required and item.status == "degraded" for item in results) else "ok"
    )
    return overall, results
