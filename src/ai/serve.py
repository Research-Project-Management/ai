"""Hardware-adaptive uvicorn server entrypoint for container and bare-metal deployments."""

from __future__ import annotations

import logging

import uvicorn

from ai.shared.config.server import ServerConfig
from ai.shared.resilience.concurrency import detect_ram_gb
from ai.shared.resilience.logging import configure_logging
from ai.shared.resilience.resource_profile import compute_worker_count, detect_cpu_count

logger = logging.getLogger(__name__)

__all__ = ["compute_worker_count", "detect_cpu_count", "detect_ram_gb", "main"]


def main() -> None:
    """Launch uvicorn with hardware-adaptive concurrency and proxy header support."""
    server_cfg = ServerConfig()
    configure_logging(app_env=server_cfg.app_env.value, log_format=server_cfg.log_format)
    host = server_cfg.host
    port = server_cfg.port
    override = server_cfg.uvicorn_workers if server_cfg.uvicorn_workers > 0 else None
    graceful_shutdown = server_cfg.uvicorn_graceful_shutdown_seconds
    forwarded_allow_ips = server_cfg.uvicorn_forwarded_allow_ips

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
