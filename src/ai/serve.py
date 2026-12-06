"""Hardware-adaptive uvicorn server entrypoint for container and bare-metal deployments."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import uvicorn

from ai.shared.config.server import ServerConfig
from ai.shared.resilience.concurrency import detect_ram_gb
from ai.shared.resilience.logging import configure_logging

logger = logging.getLogger(__name__)

_CPU_MAX_PATH = Path("/sys/fs/cgroup/cpu.max")
_WORKER_RAM_BUDGET_GB = 0.75
_DEFAULT_MAX_WORKERS = 64
_DEFAULT_GRACEFUL_SHUTDOWN_SECONDS = 30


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


def detect_cpu_count(cpu_max_path: Path = _CPU_MAX_PATH) -> int:
    """Detect effective CPU count, honoring Linux cgroup v2 CPU quotas when set."""
    host_cpus = max(1, os.cpu_count() or 1)
    cgroup_cpus = _read_cgroup_cpu_quota(cpu_max_path)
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


def _parse_optional_positive_int(
    raw: str | None,
    *,
    env_name: str = "UVICORN_WORKERS",
) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        value = int(stripped)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", env_name, raw)
        return None
    return value if value > 0 else None


def main() -> None:
    """Launch uvicorn with hardware-adaptive concurrency and proxy header support."""
    server_cfg = ServerConfig()
    configure_logging(app_env=server_cfg.app_env.value)
    host = server_cfg.host
    port = server_cfg.port
    override = _parse_optional_positive_int(
        os.getenv("UVICORN_WORKERS"), env_name="UVICORN_WORKERS"
    )
    graceful_shutdown = (
        _parse_optional_positive_int(
            os.getenv("UVICORN_GRACEFUL_SHUTDOWN_SECONDS"),
            env_name="UVICORN_GRACEFUL_SHUTDOWN_SECONDS",
        )
        or _DEFAULT_GRACEFUL_SHUTDOWN_SECONDS
    )
    forwarded_allow_ips = (
        os.getenv("UVICORN_FORWARDED_ALLOW_IPS") or "127.0.0.1"
    ).strip() or "127.0.0.1"

    cpu_count = detect_cpu_count()
    ram_gb = detect_ram_gb()
    workers = compute_worker_count(cpu_count=cpu_count, ram_gb=ram_gb, env_override=override)

    ram_label = f"{ram_gb:.2f} GiB" if ram_gb is not None else "unknown"
    logger.info(
        "Starting Flux AI service on %s:%s (cpus=%d, ram=%s, workers=%d, override=%s, drain=%ds)",
        host,
        port,
        cpu_count,
        ram_label,
        workers,
        override,
        graceful_shutdown,
    )
    uvicorn.run(
        "ai.main:app",
        host=host,
        port=port,
        workers=workers,
        proxy_headers=True,
        forwarded_allow_ips=forwarded_allow_ips,
        timeout_graceful_shutdown=graceful_shutdown,
    )


if __name__ == "__main__":
    main()
