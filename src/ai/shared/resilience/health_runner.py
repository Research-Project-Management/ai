"""Concurrent health probe evaluator with per-probe timeout isolation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Literal

from ai.shared.contracts.health import ComponentStatus, HealthProbe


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


__all__ = ["evaluate_health"]
