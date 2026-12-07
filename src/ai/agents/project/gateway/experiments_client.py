"""Sub-client handling Backend `modules/experiments` endpoints."""

from __future__ import annotations

import asyncio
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

    async def list_experiment_artifacts(
        self,
        project_id: str,
        *,
        kind: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        artifact_params = {"kind": kind.strip()} if kind and kind.strip() else None
        capsule_params = {"runId": run_id.strip()} if run_id and run_id.strip() else None
        raw_artifacts, raw_capsules, raw_protocols = await asyncio.gather(
            self._transport.request(
                "GET",
                f"/api/v1/spaces/{pid}/experiment-artifacts",
                params=artifact_params,
            ),
            self._transport.request(
                "GET",
                f"/api/v1/spaces/{pid}/experiment-governance/capsules",
                params=capsule_params,
            ),
            self._transport.request(
                "GET",
                f"/api/v1/spaces/{pid}/experiment-governance/protocols",
            ),
        )
        clean_run_id = run_id.strip() if run_id and run_id.strip() else ""
        artifacts = [
            _parse_artifact(item)
            for item in _unwrap_items(raw_artifacts, "artifacts")
            if item.get("id")
        ]
        if clean_run_id:
            artifacts = [
                art
                for art in artifacts
                if any(link.get("run_id") == clean_run_id for link in art.get("run_links", ()))
            ]
        capsules = [
            _parse_capsule(item)
            for item in _unwrap_items(raw_capsules, "capsules")
            if item.get("id")
        ]
        protocols = [
            _parse_protocol(item)
            for item in _unwrap_items(raw_protocols, "protocols")
            if item.get("id")
        ]
        return {
            "artifacts": artifacts[:50],
            "capsules": capsules[:30],
            "protocols": protocols[:30],
        }

    async def list_manuscript_syncs(
        self,
        project_id: str,
        *,
        page_id: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        pid = encode_seg(project_id)
        params: dict[str, Any] = {
            "pageId": page_id.strip() if page_id and page_id.strip() else None,
            "experimentId": experiment_id.strip() if experiment_id and experiment_id.strip() else None,
            "runId": run_id.strip() if run_id and run_id.strip() else None,
        }
        raw = await self._transport.request(
            "GET",
            f"/api/v1/spaces/{pid}/experiment-runs/manuscript-syncs",
            params=params,
        )
        return _unwrap_items(raw, "syncs")

    async def create_sweep(
        self,
        project_id: str,
        *,
        experiment_id: str,
        name: str,
        objective_key: str,
        objective_direction: Literal["maximize", "minimize"] = "maximize",
        method: Literal["bayesian", "grid", "random", "manual"] = "bayesian",
        max_trials: int | None = None,
        search_space: Mapping[str, Any] | None = None,
        pruner_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        body: dict[str, Any] = {
            "experimentId": experiment_id.strip(),
            "name": name.strip(),
            "objectiveKey": objective_key.strip(),
            "objectiveDirection": objective_direction,
            "method": method,
        }
        if max_trials is not None and max_trials >= 1:
            body["maxTrials"] = int(max_trials)
        if search_space:
            body["searchSpace"] = dict(search_space)
        if pruner_config:
            body["prunerConfig"] = dict(pruner_config)
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/experiment-governance/sweeps",
            json_body=body,
        )
        if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
            return raw["data"]
        return raw if isinstance(raw, dict) else {}

    async def create_protocol(
        self,
        project_id: str,
        *,
        code: str,
        title: str,
        version: str = "1.0",
        abstract: str | None = None,
        doi: str | None = None,
        steps: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        body: dict[str, Any] = {
            "code": code.strip().upper()[:32],
            "title": title.strip()[:255],
            "version": version.strip() or "1.0",
            "steps": [dict(step) for step in steps],
        }
        if abstract and abstract.strip():
            body["abstract"] = abstract.strip()
        if doi and doi.strip():
            body["doi"] = doi.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/experiment-governance/protocols",
            json_body=body,
        )
        if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
            return raw["data"]
        return raw if isinstance(raw, dict) else {}

    async def sync_latex_to_page(
        self,
        project_id: str,
        *,
        page_id: str,
        run_ids: Sequence[str],
        metric_keys: Sequence[str],
        target_path: str | None = None,
        style: Literal["booktabs", "ieee", "plain"] = "booktabs",
        group_by_seed: bool = True,
        use_siunitx: bool = False,
        include_significance: bool = True,
        caption: str | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        pid = encode_seg(project_id)
        body: dict[str, Any] = {
            "pageId": page_id.strip(),
            "runIds": [rid.strip() for rid in run_ids if rid and rid.strip()],
            "metricKeys": [mk.strip() for mk in metric_keys if mk and mk.strip()],
            "style": style,
            "groupBySeed": group_by_seed,
            "useSiunitx": use_siunitx,
            "includeSignificance": include_significance,
        }
        if target_path and target_path.strip():
            body["targetPath"] = target_path.strip()
        if caption and caption.strip():
            body["caption"] = caption.strip()
        if label and label.strip():
            body["label"] = label.strip()
        raw = await self._transport.request(
            "POST",
            f"/api/v1/spaces/{pid}/experiment-runs/sync-to-page",
            json_body=body,
        )
        if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
            return raw["data"]
        return raw if isinstance(raw, dict) else {}


def _parse_artifact(entry: dict[str, Any]) -> dict[str, Any]:
    raw_links = entry.get("runLinks")
    run_links: list[dict[str, str]] = []
    if isinstance(raw_links, list):
        for link in raw_links:
            if isinstance(link, dict) and link.get("runId"):
                run_links.append(
                    {
                        "run_id": str(link["runId"]),
                        "role": str(link.get("role") or "output"),
                    }
                )
    row: dict[str, Any] = {
        "id": str(entry.get("id") or ""),
        "name": str(entry.get("name") or "").strip(),
        "version": str(entry.get("version") or "v1").strip(),
        "kind": str(entry.get("kind") or "").strip(),
        "stage": str(entry.get("stage") or "").strip(),
        "run_links": run_links,
    }
    if entry.get("sha256"):
        row["sha256"] = str(entry["sha256"])[:16]
    if isinstance(entry.get("sizeBytes"), int | float):
        row["size_bytes"] = int(entry["sizeBytes"])
    return row


def _parse_capsule(entry: dict[str, Any]) -> dict[str, Any]:
    run_obj = as_dict(entry.get("run"))
    manifest_completeness = as_dict(as_dict(entry.get("manifest")).get("completeness"))
    raw_score = (
        entry.get("completenessScore")
        if isinstance(entry.get("completenessScore"), int | float)
        else manifest_completeness.get("score")
    )
    row: dict[str, Any] = {
        "id": str(entry.get("id") or ""),
        "run_id": str(entry.get("runId") or run_obj.get("id") or ""),
        "completeness_score": int(raw_score) if isinstance(raw_score, int | float) else 0,
    }
    if run_obj.get("name"):
        row["run_name"] = str(run_obj["name"])
    if entry.get("gitCommit"):
        row["git_commit"] = str(entry["gitCommit"])[:12]
    if entry.get("protocolId"):
        row["protocol_id"] = str(entry["protocolId"])
    return row


def _parse_protocol(entry: dict[str, Any]) -> dict[str, Any]:
    steps = entry.get("steps")
    return {
        "id": str(entry.get("id") or ""),
        "title": str(entry.get("title") or "").strip(),
        "version": int(entry["version"]) if isinstance(entry.get("version"), int | float) else 1,
        "step_count": len(steps) if isinstance(steps, list) else 0,
    }
