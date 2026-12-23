"""Thread-safe per-tool and per-(role, model) LLM execution metrics registries."""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import wraps
from math import log2

_MAX_LLM_STATS_ENTRIES = 256
_MAX_LATENCY_SAMPLES = 512


def _quantile(values: Sequence[float], percentile: float) -> float:
    """Return a bounded nearest-rank quantile for latency diagnostics."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(percentile * len(ordered) + 0.999999) - 1))
    return round(ordered[index], 2)


@dataclass
class _ToolStat:
    calls: int = 0
    errors: int = 0
    cache_hits: int = 0
    total_latency_ms: float = 0.0
    latency_samples: deque[float] = field(
        default_factory=lambda: deque(maxlen=_MAX_LATENCY_SAMPLES)
    )


class ToolExecutionMetrics:
    """Thread-safe per-tool latency, error, and cache-hit counter registry."""

    def __init__(self, *, max_tools: int = 256) -> None:
        self._stats: dict[str, _ToolStat] = defaultdict(_ToolStat)
        self._max_tools = max(16, max_tools)
        self._lock = threading.Lock()

    def record_call(
        self,
        tool_name: str,
        *,
        latency_ms: float,
        ok: bool,
        cache_hit: bool = False,
    ) -> None:
        """Record a single tool execution outcome and elapsed latency in milliseconds."""
        clean_name = tool_name.strip() or "unknown"
        bounded_latency = max(0.0, float(latency_ms))
        with self._lock:
            if clean_name not in self._stats and len(self._stats) >= self._max_tools:
                clean_name = "other"
            stat = self._stats[clean_name]
            stat.calls += 1
            if not ok:
                stat.errors += 1
            if cache_hit:
                stat.cache_hits += 1
            stat.total_latency_ms += bounded_latency
            stat.latency_samples.append(bounded_latency)

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        """Return a JSON-ready metrics breakdown per tool including computed avg_latency_ms."""
        with self._lock:
            out: dict[str, dict[str, int | float]] = {}
            for name, stat in self._stats.items():
                avg = stat.total_latency_ms / stat.calls if stat.calls > 0 else 0.0
                out[name] = {
                    "calls": stat.calls,
                    "errors": stat.errors,
                    "cache_hits": stat.cache_hits,
                    "total_latency_ms": round(stat.total_latency_ms, 2),
                    "avg_latency_ms": round(avg, 2),
                }
            return out

    def latency_snapshot(self) -> dict[str, dict[str, int | float]]:
        """Return percentile diagnostics without changing the stable counter snapshot."""
        with self._lock:
            return {
                name: {
                    "calls": stat.calls,
                    "p50_latency_ms": _quantile(stat.latency_samples, 0.50),
                    "p95_latency_ms": _quantile(stat.latency_samples, 0.95),
                    "max_latency_ms": round(max(stat.latency_samples), 2)
                    if stat.latency_samples
                    else 0.0,
                }
                for name, stat in self._stats.items()
            }


@dataclass
class _LLMStat:
    role: str
    model: str
    calls: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    latency_samples: deque[float] = field(
        default_factory=lambda: deque(maxlen=_MAX_LATENCY_SAMPLES)
    )
    outcome_samples: deque[tuple[float, bool]] = field(
        default_factory=lambda: deque(maxlen=_MAX_LATENCY_SAMPLES)
    )


class LLMCallMetrics:
    """Thread-safe per-(role, model) LLM latency, error, and token counter registry."""

    def __init__(self, *, max_entries: int = _MAX_LLM_STATS_ENTRIES) -> None:
        self._max_entries = max(1, max_entries)
        self._stats: dict[str, _LLMStat] = {}
        self._lock = threading.Lock()

    def record_call(
        self,
        role: str,
        model: str,
        *,
        latency_ms: float,
        ok: bool,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float | None = None,
    ) -> None:
        """Record a single LLM invocation by `(role, model)` with latency and token usage."""
        clean_role = role.strip() or "default"
        clean_model = model.strip() or "unknown"
        key = f"{clean_role}:{clean_model}"
        bounded_latency = max(0.0, float(latency_ms))
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        with self._lock:
            stat = self._stats.get(key)
            if stat is None and len(self._stats) >= self._max_entries:
                clean_model = "other"
                key = f"{clean_role}:other"
                stat = self._stats.get(key)
                if stat is None:
                    evict_key = next(
                        (k for k in self._stats if not k.endswith(":other")),
                        next(iter(self._stats)),
                    )
                    evicted = self._stats.pop(evict_key)
                    stat = _LLMStat(role=clean_role, model=clean_model)
                    if evicted.role == clean_role:
                        stat.calls = evicted.calls
                        stat.errors = evicted.errors
                        stat.input_tokens = evicted.input_tokens
                        stat.output_tokens = evicted.output_tokens
                        stat.estimated_cost_usd = evicted.estimated_cost_usd
                        stat.total_latency_ms = evicted.total_latency_ms
                        stat.latency_samples.extend(evicted.latency_samples)
                    self._stats[key] = stat
            elif stat is None:
                stat = _LLMStat(role=clean_role, model=clean_model)
                self._stats[key] = stat
            stat.calls += 1
            if not ok:
                stat.errors += 1
            stat.input_tokens += in_tok
            stat.output_tokens += out_tok
            if estimated_cost_usd is not None:
                stat.estimated_cost_usd += max(0.0, float(estimated_cost_usd))
            stat.total_latency_ms += bounded_latency
            stat.latency_samples.append(bounded_latency)
            stat.outcome_samples.append((time.monotonic(), ok))

    def snapshot(self) -> dict[str, dict[str, int | float | str]]:
        """Return JSON-ready breakdown keyed by `role:model` including `avg_latency_ms`."""
        with self._lock:
            out: dict[str, dict[str, int | float | str]] = {}
            for key, stat in self._stats.items():
                avg = stat.total_latency_ms / stat.calls if stat.calls > 0 else 0.0
                out[key] = {
                    "role": stat.role,
                    "model": stat.model,
                    "calls": stat.calls,
                    "errors": stat.errors,
                    "input_tokens": stat.input_tokens,
                    "output_tokens": stat.output_tokens,
                    "estimated_cost_usd": round(stat.estimated_cost_usd, 8),
                    "total_latency_ms": round(stat.total_latency_ms, 2),
                    "avg_latency_ms": round(avg, 2),
                }
            return out

    def latency_snapshot(self) -> dict[str, dict[str, int | float | str]]:
        """Return per-role/model percentile diagnostics for latency baselining."""
        with self._lock:
            return {
                key: {
                    "role": stat.role,
                    "model": stat.model,
                    "calls": stat.calls,
                    "p50_latency_ms": _quantile(stat.latency_samples, 0.50),
                    "p95_latency_ms": _quantile(stat.latency_samples, 0.95),
                    "max_latency_ms": round(max(stat.latency_samples), 2)
                    if stat.latency_samples
                    else 0.0,
                }
                for key, stat in self._stats.items()
            }

    def recent_snapshot(
        self, *, window_seconds: float = 300.0
    ) -> dict[str, dict[str, int | float | str]]:
        """Return bounded health observations from the recent rolling window.

        Cumulative counters remain available through :meth:`snapshot` for audit and
        evaluation reports. Operational health must use this window so old test or
        transient failures do not permanently mark a provider as degraded.
        """
        horizon = max(1.0, float(window_seconds))
        cutoff = time.monotonic() - horizon
        with self._lock:
            out: dict[str, dict[str, int | float | str]] = {}
            for key, stat in self._stats.items():
                recent = [ok for timestamp, ok in stat.outcome_samples if timestamp >= cutoff]
                calls = len(recent)
                errors = sum(1 for ok in recent if not ok)
                out[key] = {
                    "role": stat.role,
                    "model": stat.model,
                    "calls": calls,
                    "errors": errors,
                    "error_rate": round(errors / calls, 6) if calls else 0.0,
                    "window_seconds": horizon,
                }
            return out


@dataclass
class _StageStat:
    calls: int = 0
    errors: int = 0
    total_latency_ms: float = 0.0
    latency_samples: deque[float] = field(
        default_factory=lambda: deque(maxlen=_MAX_LATENCY_SAMPLES)
    )


class StageExecutionMetrics:
    """Bounded aggregate timing for privacy-safe orchestrator stage diagnostics."""

    def __init__(self, *, max_stages: int = 64) -> None:
        self._stats: dict[str, _StageStat] = {}
        self._max_stages = max(8, max_stages)
        self._lock = threading.Lock()

    def record(self, stage: str, *, latency_ms: float, ok: bool) -> None:
        """Record one stage execution without retaining request content or identifiers."""
        clean_stage = stage.strip() or "unknown"
        bounded_latency = max(0.0, float(latency_ms))
        with self._lock:
            if clean_stage not in self._stats and len(self._stats) >= self._max_stages:
                clean_stage = "other"
            stat = self._stats.setdefault(clean_stage, _StageStat())
            stat.calls += 1
            if not ok:
                stat.errors += 1
            stat.total_latency_ms += bounded_latency
            stat.latency_samples.append(bounded_latency)

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        """Return stage counts and averages for health/metrics endpoints."""
        with self._lock:
            return {
                stage: {
                    "calls": stat.calls,
                    "errors": stat.errors,
                    "total_latency_ms": round(stat.total_latency_ms, 2),
                    "avg_latency_ms": round(stat.total_latency_ms / stat.calls, 2)
                    if stat.calls
                    else 0.0,
                }
                for stage, stat in self._stats.items()
            }

    def latency_snapshot(self) -> dict[str, dict[str, int | float]]:
        """Return p50/p95/max stage timings from a bounded in-memory sample window."""
        with self._lock:
            return {
                stage: {
                    "calls": stat.calls,
                    "p50_latency_ms": _quantile(stat.latency_samples, 0.50),
                    "p95_latency_ms": _quantile(stat.latency_samples, 0.95),
                    "max_latency_ms": round(max(stat.latency_samples), 2)
                    if stat.latency_samples
                    else 0.0,
                }
                for stage, stat in self._stats.items()
            }


def measure_stage(metrics: StageExecutionMetrics, stage: str):
    """Return a decorator for async/sync graph nodes with bounded error-safe timing."""

    def decorator(fn):
        @wraps(fn)
        async def wrapped(*args, **kwargs):
            started = time.perf_counter()
            ok = False
            try:
                result = fn(*args, **kwargs)
                if hasattr(result, "__await__"):
                    result = await result
                ok = True
                return result
            finally:
                metrics.record(stage, latency_ms=(time.perf_counter() - started) * 1000.0, ok=ok)

        return wrapped

    return decorator


class ClassificationMetrics:
    """Thread-safe counters for privacy-preserving input-classification telemetry."""

    def __init__(self) -> None:
        self._counts: defaultdict[str, int] = defaultdict(int)
        self._dimensions: dict[str, Counter[str]] = {
            "intent": Counter(),
            "domain": Counter(),
            "disposition": Counter(),
            "topology": Counter(),
        }
        self._confidence_sum = 0.0
        self._context_fact_sum = 0
        self._lock = threading.Lock()

    def record(
        self,
        *,
        confidence: float,
        ambiguity: str,
        risk_level: str,
        requires_approval: bool,
        intent: str | None = None,
        domains: tuple[str, ...] = (),
        disposition: str | None = None,
        topology: str | None = None,
        context_fact_count: int = 0,
    ) -> None:
        bounded_confidence = min(1.0, max(0.0, float(confidence)))
        confidence_bucket = (
            "0.00-0.49"
            if bounded_confidence < 0.5
            else "0.50-0.79"
            if bounded_confidence < 0.8
            else "0.80-1.00"
        )
        with self._lock:
            self._counts["total"] += 1
            self._counts[f"ambiguity:{ambiguity}"] += 1
            self._counts[f"risk:{risk_level}"] += 1
            self._counts[f"confidence:{confidence_bucket}"] += 1
            self._confidence_sum += bounded_confidence
            self._context_fact_sum += max(0, int(context_fact_count))
            if intent:
                self._dimensions["intent"][intent] += 1
            for domain in domains:
                self._dimensions["domain"][domain] += 1
            if disposition:
                self._dimensions["disposition"][disposition] += 1
            if topology:
                self._dimensions["topology"][topology] += 1
            if bounded_confidence < 0.5:
                self._counts["low_confidence"] += 1
            if requires_approval:
                self._counts["approval_required"] += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def health_snapshot(self) -> dict[str, object]:
        """Return counters plus conservative operational alerts for the current process."""
        counts = self.snapshot()
        quality = self.quality_snapshot()
        total = counts.get("total", 0)
        low_confidence = counts.get("low_confidence", 0)
        approval_required = counts.get("approval_required", 0)
        return {
            "counters": counts,
            "quality": quality,
            "alerts": {
                "low_confidence_rate_high": total > 0 and low_confidence / total >= 0.5,
                "approval_rate_high": total > 0 and approval_required / total >= 0.5,
            },
        }

    def quality_snapshot(self) -> dict[str, object]:
        """Return bounded distributions suitable for a metrics backend or drift job."""
        with self._lock:
            total = self._counts.get("total", 0)
            return {
                "sample_count": total,
                "mean_confidence": round(self._confidence_sum / total, 6) if total else 0.0,
                "mean_context_fact_count": round(self._context_fact_sum / total, 6)
                if total
                else 0.0,
                "distributions": {
                    name: dict(sorted(values.items())) for name, values in self._dimensions.items()
                },
            }


def _normalized_distribution(values: dict[str, int | float]) -> dict[str, float]:
    total = sum(max(0.0, float(value)) for value in values.values())
    if total <= 0:
        return {}
    return {key: max(0.0, float(value)) / total for key, value in values.items()}


def jensen_shannon_divergence(
    left: dict[str, int | float],
    right: dict[str, int | float],
) -> float:
    """Compare two categorical distributions without requiring scipy."""
    left_normalized = _normalized_distribution(left)
    right_normalized = _normalized_distribution(right)
    keys = set(left_normalized) | set(right_normalized)
    if not keys:
        return 0.0
    divergence = 0.0
    for key in keys:
        left_probability = left_normalized.get(key, 0.0)
        right_probability = right_normalized.get(key, 0.0)
        midpoint = (left_probability + right_probability) / 2.0
        if left_probability > 0:
            divergence += 0.5 * left_probability * log2(left_probability / midpoint)
        if right_probability > 0:
            divergence += 0.5 * right_probability * log2(right_probability / midpoint)
    return round(divergence, 6)


def compare_classification_drift(
    baseline: dict[str, dict[str, int | float]],
    current: dict[str, dict[str, int | float]],
    *,
    threshold: float = 0.1,
) -> dict[str, object]:
    """Return per-dimension JS divergence and a conservative drift decision."""
    dimensions = sorted(set(baseline) | set(current))
    divergences = {
        dimension: jensen_shannon_divergence(
            baseline.get(dimension, {}), current.get(dimension, {})
        )
        for dimension in dimensions
    }
    return {
        "threshold": threshold,
        "divergences": divergences,
        "drifted_dimensions": sorted(
            dimension for dimension, value in divergences.items() if value >= threshold
        ),
        "drift_detected": any(value >= threshold for value in divergences.values()),
    }


__all__ = [
    "ClassificationMetrics",
    "LLMCallMetrics",
    "ToolExecutionMetrics",
    "compare_classification_drift",
    "jensen_shannon_divergence",
]
