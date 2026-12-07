"""URL builders and response envelope normalizers for Flux Experiments HTTP adapters (Ring 2b)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai.agents.experiment.domain.resolution import build_space_resource_path


def experiments_path(space_id: str, *segments: str) -> str:
    """Build `/api/v1/spaces/{space_id}/experiments/...` paths."""
    return build_space_resource_path(space_id, "experiments", *segments)


def runs_path(space_id: str, *segments: str) -> str:
    """Build `/api/v1/spaces/{space_id}/experiment-runs/...` paths."""
    return build_space_resource_path(space_id, "experiment-runs", *segments)


def artifacts_path(space_id: str, *segments: str) -> str:
    """Build `/api/v1/spaces/{space_id}/experiment-artifacts/...` paths."""
    return build_space_resource_path(space_id, "experiment-artifacts", *segments)


def governance_path(space_id: str, *segments: str) -> str:
    """Build `/api/v1/spaces/{space_id}/experiment-governance/...` paths."""
    return build_space_resource_path(space_id, "experiment-governance", *segments)


def extract_dict_list(
    payload: Any,
    *,
    keys: Sequence[str] = (
        "items",
        "runs",
        "experiments",
        "artifacts",
        "protocols",
        "sweeps",
        "capsules",
        "links",
        "syncs",
        "logs",
        "evaluations",
        "results",
    ),
) -> list[dict[str, Any]]:
    """Extract a list of JSON objects from either a raw list or a paginated response dict."""
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in keys:
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return [dict(item) for item in candidate if isinstance(item, dict)]
    return []


def ensure_dict(payload: Any) -> dict[str, Any]:
    """Normalize an unwrapped Backend response payload into a JSON dictionary."""
    if isinstance(payload, dict):
        return dict(payload)
    return {"result": payload}
