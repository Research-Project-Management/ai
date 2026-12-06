"""Sub-client handling Backend `modules/experiments` endpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ai.agents.project.gateway.transport import as_dict, encode_seg
from ai.shared.gateway.transport import BackendTransport


def _unwrap_items(raw: Any, *keys: str) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in (*keys, "items", "data", "experiments", "runs"):
            val = raw.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
    return []


def _parse_experiment(entry: dict[str, Any]) -> dict[str, Any]:
    count_obj = as_dict(entry.get("_count"))
    run_count = count_obj.get("runs") if "runs" in count_obj else entry.get("runCount")
    row: dict[str, Any] = {
        "id": str(entry.get("id") or ""),
        "code": str(entry.get("code") or "").strip(),
        "name": str(entry.get("name") or "").strip(),
        "domain": str(entry.get("domain") or "").strip(),
        "run_count": int(run_count) if isinstance(run_count, int | float) else 0,
    }
    if entry.get("hypothesis"):
        row["hypothesis"] = str(entry["hypothesis"]).strip()[:240]
    if entry.get("protocolId"):
        row["protocol_id"] = str(entry["protocolId"])
    if entry.get("paperRefId"):
        row["paper_ref_id"] = str(entry["paperRefId"])
    if entry.get("createdAt"):
        row["created_at"] = str(entry["createdAt"])
    return row


def _parse_run(entry: dict[str, Any]) -> dict[str, Any]:
    exp_obj = as_dict(entry.get("experiment"))
    row: dict[str, Any] = {
        "id": str(entry.get("id") or ""),
        "experiment_id": str(entry.get("experimentId") or exp_obj.get("id") or ""),
        "name": str(entry.get("name") or "").strip(),
        "status": str(entry.get("status") or "").strip(),
        "is_baseline": bool(entry.get("isBaseline")),
        "is_sota": bool(entry.get("isSota")),
        "is_starred": bool(entry.get("isStarred")),
        "hyperparameters": as_dict(entry.get("hyperparameters")),
        "summary_metrics": as_dict(entry.get("summaryMetrics")),
    }
    if exp_obj.get("code"):
        row["experiment_code"] = str(exp_obj["code"])
    if exp_obj.get("name"):
        row["experiment_name"] = str(exp_obj["name"])
    if entry.get("sweepId"):
        row["sweep_id"] = str(entry["sweepId"])
    if entry.get("device"):
        row["device"] = str(entry["device"])
    if entry.get("gitBranch"):
        row["git_branch"] = str(entry["gitBranch"])
    if entry.get("gitCommit"):
        row["git_commit"] = str(entry["gitCommit"])[:12]
    if isinstance(entry.get("durationMs"), int | float):
        row["duration_ms"] = int(entry["durationMs"])
    if entry.get("createdAt"):
        row["created_at"] = str(entry["createdAt"])
    return row


class ExperimentsClient:
    """Adapter for `/api/v1/spaces/:spaceId/experiments`, `/experiment-runs` & `/experiment-governance`."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def list_experiments(
        self,
        project_id: str,
        *,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        pid = encode_seg(project_id)
        params = {"includeDeleted": "true"} if include_deleted else None
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{pid}/experiments",
            params=params,
        )
        return [_parse_experiment(item) for item in _unwrap_items(raw, "experiments")]

    async def list_experiment_runs(
        self,
        project_id: str,
        *,
        experiment_id: str | None = None,
        sweep_id: str | None = None,
        status: str | None = None,
        search: str = "",
        starred: bool = False,
        limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        pid = encode_seg(project_id)
        params: dict[str, Any] = {
            "experimentId": experiment_id.strip() if experiment_id and experiment_id.strip() else None,
            "sweepId": sweep_id.strip() if sweep_id and sweep_id.strip() else None,
            "status": status.strip() if status and status.strip() else None,
            "search": search.strip() or None,
            "starred": "true" if starred else None,
            "limit": max(1, min(limit, 100)),
        }
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{pid}/experiment-runs",
            params=params,
        )
        entries = _unwrap_items(raw, "items", "runs")
        runs = [_parse_run(item) for item in entries if item.get("id")]
        total = (
            int(raw["total"])
            if isinstance(raw, dict) and isinstance(raw.get("total"), int)
            else len(runs)
        )
        return runs, max(total, len(runs))

    async def compare_experiment_runs(
        self,
        project_id: str,
        *,
        run_ids: Sequence[str],
        metric_directions: Mapping[str, Literal["minimize", "maximize"]] | None = None,
        objective_keys: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        body: dict[str, Any] = {
            "runIds": [rid.strip() for rid in run_ids if rid.strip()],
        }
        if metric_directions:
            body["metricDirections"] = dict(metric_directions)
        if objective_keys:
            clean_keys = [k.strip() for k in objective_keys if k.strip()]
            if clean_keys:
                body["objectiveKeys"] = clean_keys
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/experiment-runs/compare",
            json_body=body,
        )
        if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
            return raw["data"]
        return raw if isinstance(raw, dict) else {}

    async def analyze_sweep(self, project_id: str, sweep_id: str) -> dict[str, Any]:
        pid = encode_seg(project_id)
        sid = encode_seg(sweep_id)
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{pid}/experiment-governance/sweeps/{sid}/analysis",
        )
        if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
            return raw["data"]
        return raw if isinstance(raw, dict) else {}
