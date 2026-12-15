"""Deep readiness and resilience observability endpoints."""

import os
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response, status

from ai.api.kernel.admission.dependencies import (
    get_container,
    get_health_probes,
    get_server_config,
    get_token_budget,
)
from ai.api.kernel.admission.security import (
    verify_internal_key,
    verify_metrics_key,
)
from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.schemas import HealthResponse
from ai.shared.config.server import ServerConfig
from ai.shared.contracts.health import HealthProbe
from ai.shared.resilience.health_runner import evaluate_health
from ai.shared.resilience.prometheus import render_prometheus_metrics
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile
from ai.shared.resilience.token_budget import TokenBudget

router = APIRouter(tags=["health"])


def _collect_runtime_snapshots(
    container: RuntimeContainerPort,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any], dict[str, int]]:
    return (
        container.circuit_breakers.snapshot(),
        container.tool_metrics.snapshot(),
        container.llm_metrics.snapshot(),
        container.ingestion_job_runner.snapshot(),
    )


@router.get("/health/live")
async def liveness() -> dict[str, str]:
    """Lightweight process liveness probe (never blocks on external dependencies)."""
    return {"status": "ok"}


@router.get("/health", response_model=HealthResponse)
@router.get("/health/ready", response_model=HealthResponse)
async def health(
    response: Response,
    server_cfg: Annotated[ServerConfig, Depends(get_server_config)],
    probes: Annotated[tuple[HealthProbe, ...], Depends(get_health_probes)],
) -> HealthResponse:
    """Run Postgres, Redis, and Qdrant probes concurrently and report 503 if degraded."""
    overall_status, components = await evaluate_health(probes, timeout_seconds=2.0)
    if overall_status == "degraded":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status=overall_status,
        app_env=server_cfg.app_env.value,
        components=components,
    )


@router.get("/health/resilience", dependencies=[Depends(verify_internal_key)])
async def resilience_health(
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
) -> dict[str, Any]:
    """Return Circuit Breaker states, tool & LLM metrics, queue depth, and token quotas."""
    breakers, tool_metrics, llm_metrics, ingestion_queue = _collect_runtime_snapshots(container)
    profile = resolve_adaptive_resource_profile(
        uvicorn_workers_override=container.settings.server.uvicorn_workers,
    )
    cache_snapshot_fn = getattr(container.retrieval_engine, "cache_snapshot", None)
    cache_stats = cache_snapshot_fn() if callable(cache_snapshot_fn) else {}
    return {
        "circuit_breakers": breakers,
        "tool_metrics": tool_metrics,
        "llm_metrics": llm_metrics,
        "tool_latency_quantiles": container.tool_metrics.latency_snapshot(),
        "llm_latency_quantiles": container.llm_metrics.latency_snapshot(),
        "stage_metrics": container.stage_metrics.snapshot(),
        "stage_latency_quantiles": container.stage_metrics.latency_snapshot(),
        "llm_lifecycle": container.llm_lifecycle.snapshot(),
        "classification_metrics": container.classification_metrics.health_snapshot(),
        "ingestion_queue": ingestion_queue,
        "token_budget": await token_budget.snapshot(),
        "resource_profile": {
            **profile.to_telemetry_dict(),
            **(cache_stats if isinstance(cache_stats, dict) else {}),
        },
    }


@router.get("/metrics", dependencies=[Depends(verify_metrics_key)])
async def prometheus_metrics(
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> Response:
    """Expose runtime tool, LLM, breaker, and ingestion queue metrics in Prometheus 0.0.4 text."""
    breakers, tool_metrics, llm_metrics, ingestion_queue = _collect_runtime_snapshots(container)
    payload = render_prometheus_metrics(
        tool_metrics=tool_metrics,
        llm_metrics=llm_metrics,
        circuit_breakers=breakers,
        ingestion_queue=ingestion_queue,
        active_background_runs=container.background_tasks.active_count,
        worker_pid=os.getpid(),
        classification_metrics=container.classification_metrics.snapshot(),
        stage_metrics=container.stage_metrics.snapshot(),
        stage_latency_quantiles=container.stage_metrics.latency_snapshot(),
    )
    return Response(
        content=payload,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
