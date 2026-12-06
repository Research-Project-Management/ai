"""Thread-safe per-tool and per-(role, model) LLM execution metrics registries."""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass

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


__all__ = ["LLMCallMetrics", "ToolExecutionMetrics"]
