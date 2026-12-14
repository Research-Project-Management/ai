"""Thread-safe per-tool and per-(role, model) LLM execution metrics registries."""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

_MAX_LLM_STATS_ENTRIES = 256


@dataclass
class _ToolStat:
    calls: int = 0
    errors: int = 0
    cache_hits: int = 0
    total_latency_ms: float = 0.0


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


@dataclass
class _LLMStat:
    role: str
    model: str
    calls: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_latency_ms: float = 0.0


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
    ) -> None:
        """Record a single LLM invocation by `(role, model)` with latency and token usage."""
        clean_role = role.strip() or "response"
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
                        stat.total_latency_ms = evicted.total_latency_ms
                    self._stats[key] = stat
            elif stat is None:
                stat = _LLMStat(role=clean_role, model=clean_model)
                self._stats[key] = stat
            stat.calls += 1
            if not ok:
                stat.errors += 1
            stat.input_tokens += in_tok
            stat.output_tokens += out_tok
            stat.total_latency_ms += bounded_latency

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
                    "total_latency_ms": round(stat.total_latency_ms, 2),
                    "avg_latency_ms": round(avg, 2),
                }
            return out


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
            divergence += 0.5 * left_probability * log(left_probability / midpoint, 2)
        if right_probability > 0:
            divergence += 0.5 * right_probability * log(right_probability / midpoint, 2)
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
