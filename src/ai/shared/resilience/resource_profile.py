"""Hardware-adaptive CPU, RAM, and cache sizing profile for Flux AI workers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from ai.shared.resilience.concurrency import detect_ram_gb

_CPU_MAX_PATH = Path("/sys/fs/cgroup/cpu.max")
_CGROUP_V1_CPU_QUOTA_PATH = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
_CGROUP_V1_CPU_PERIOD_PATH = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
_BYTES_PER_MIB = 1024 * 1024
_BYTES_PER_GIB = 1024 * _BYTES_PER_MIB
_WORKER_RAM_BUDGET_GB = 0.75
_DEFAULT_MAX_WORKERS = 64
_FALLBACK_RAM_GB = 1.0


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _read_cgroup_cpu_quota(cpu_max_path: Path) -> int | None:
    if not cpu_max_path.is_file():
        return None
    try:
        parts = cpu_max_path.read_text(encoding="utf-8").strip().split()
    except OSError:
        # Unreadable cgroup cpu.max; fall back to host CPU count.
        return None
    if len(parts) < 2 or parts[0] == "max":
        return None
    if not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    quota = int(parts[0])
    period = int(parts[1])
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.floor(quota / period))


def _read_cgroup_v1_cpu_quota(
    quota_path: Path = _CGROUP_V1_CPU_QUOTA_PATH,
    period_path: Path = _CGROUP_V1_CPU_PERIOD_PATH,
) -> int | None:
    """Read the Docker cgroup v1 CPU quota when cgroup v2 is unavailable."""
    try:
        quota = int(quota_path.read_text(encoding="utf-8").strip())
        period = int(period_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        # A missing or malformed v1 quota must fall back to host sizing.
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.floor(quota / period))


def detect_cpu_count(cpu_max_path: Path = _CPU_MAX_PATH) -> int:
    """Detect effective CPU count, honoring Linux cgroup v2 CPU quotas when set."""
    host_cpus = max(1, os.cpu_count() or 1)
    cgroup_cpus = _read_cgroup_cpu_quota(cpu_max_path)
    if cgroup_cpus is None and cpu_max_path == _CPU_MAX_PATH:
        cgroup_cpus = _read_cgroup_v1_cpu_quota()
    if cgroup_cpus is None:
        return host_cpus
    return max(1, min(host_cpus, cgroup_cpus))


def compute_worker_count(
    *,
    cpu_count: int,
    ram_gb: float | None,
    env_override: int | None = None,
    max_workers: int = _DEFAULT_MAX_WORKERS,
) -> int:
    """Choose safe uvicorn worker count bounded by CPU, RAM (~750 MB/worker), and `max_workers`."""
    if env_override is not None and env_override > 0:
        return env_override

    workers = max(1, cpu_count)
    if ram_gb is not None:
        ram_cap = max(1, int(ram_gb // _WORKER_RAM_BUDGET_GB))
        workers = min(workers, ram_cap)
    return max(1, min(workers, max_workers))


@dataclass(frozen=True, slots=True)
class AdaptiveAiResourceProfile:
    """Hardware-proportional RAM cache ceilings and concurrency budgets per AI worker."""

    cpu_count: int
    detected_ram_bytes: int
    worker_count: int
    l1_doc_cache_max_bytes: int
    l1_doc_cache_max_docs: int
    l1_aux_cache_max_bytes: int
    parse_concurrency: int
    write_behind_concurrency: int
    recommended_redis_cache_mb: int

    def to_telemetry_dict(self) -> dict[str, int | float]:
        """Serialize resource budgets cleanly for `/health/resilience` observability."""
        return {
            "cpu_count": self.cpu_count,
            "detected_ram_mb": round(self.detected_ram_bytes / _BYTES_PER_MIB, 1),
            "worker_count": self.worker_count,
            "l1_doc_cache_max_mb": round(self.l1_doc_cache_max_bytes / _BYTES_PER_MIB, 1),
            "l1_doc_cache_max_docs": self.l1_doc_cache_max_docs,
            "l1_aux_cache_max_mb": round(self.l1_aux_cache_max_bytes / _BYTES_PER_MIB, 1),
            "parse_concurrency": self.parse_concurrency,
            "write_behind_concurrency": self.write_behind_concurrency,
            "recommended_redis_cache_mb": self.recommended_redis_cache_mb,
        }


def resolve_adaptive_resource_profile(
    *,
    cpu_count: int | None = None,
    ram_gb: float | None = None,
    uvicorn_workers_override: int = 0,
) -> AdaptiveAiResourceProfile:
    """Derive per-worker RAM and concurrency limits dynamically from hardware telemetry."""
    eff_cpus = max(1, cpu_count if cpu_count is not None else detect_cpu_count())
    detected_gb = ram_gb if ram_gb is not None else detect_ram_gb()
    eff_ram_gb = detected_gb if (detected_gb is not None and detected_gb > 0) else _FALLBACK_RAM_GB
    ram_bytes = int(eff_ram_gb * _BYTES_PER_GIB)
    workers = compute_worker_count(
        cpu_count=eff_cpus,
        ram_gb=eff_ram_gb,
        env_override=uvicorn_workers_override if uvicorn_workers_override > 0 else None,
    )

    l1_doc_max_bytes = _clamp_int(
        int(ram_bytes * 0.15) // workers,
        32 * _BYTES_PER_MIB,
        512 * _BYTES_PER_MIB,
    )
    l1_doc_max_docs = _clamp_int(l1_doc_max_bytes // (128 * 1024), 64, 2048)
    l1_aux_max_bytes = _clamp_int(
        int(ram_bytes * 0.05) // workers,
        16 * _BYTES_PER_MIB,
        128 * _BYTES_PER_MIB,
    )
    parse_conc = _clamp_int(eff_cpus - 1, 2, 12)
    write_behind_conc = _clamp_int(eff_cpus // 2, 2, 8)
    rec_redis_mb = _clamp_int(int((ram_bytes / _BYTES_PER_MIB) * 0.25), 128, 4096)

    return AdaptiveAiResourceProfile(
        cpu_count=eff_cpus,
        detected_ram_bytes=ram_bytes,
        worker_count=workers,
        l1_doc_cache_max_bytes=l1_doc_max_bytes,
        l1_doc_cache_max_docs=l1_doc_max_docs,
        l1_aux_cache_max_bytes=l1_aux_max_bytes,
        parse_concurrency=parse_conc,
        write_behind_concurrency=write_behind_conc,
        recommended_redis_cache_mb=rec_redis_mb,
    )


__all__ = [
    "AdaptiveAiResourceProfile",
    "compute_worker_count",
    "detect_cpu_count",
    "resolve_adaptive_resource_profile",
]
