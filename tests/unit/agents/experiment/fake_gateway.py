"""Stateful in-memory `ExperimentGateway` fake for deterministic unit & integration testing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.experiment.domain.models import (
    ArtifactRecord,
    CapsuleRecord,
    ExperimentSummary,
    ProtocolRecord,
    ProtocolStepRecord,
    RunSummaryRecord,
    SweepRecord,
    WorkItemLinkRecord,
)
from ai.agents.experiment.domain.ports import (
    ArtifactsPort,
    ExperimentAnalyticsPort,
    ExperimentGatewayError,
    GovernancePort,
    GroupsPort,
    RunsPort,
)


class InMemoryFakeExperimentGateway:
    """In-memory adapter implementing all 5 `ExperimentGateway` sub-ports."""

    def __init__(self) -> None:
        self.experiments_store: dict[tuple[str, str], ExperimentSummary] = {}
        self.runs_store: dict[tuple[str, str], RunSummaryRecord] = {}
        self.run_metrics: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.run_logs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.run_evals: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.work_item_links: list[tuple[str, WorkItemLinkRecord]] = []
        self.artifacts_store: dict[tuple[str, str], ArtifactRecord] = {}
        self.artifact_links: list[dict[str, str]] = []
        self.protocols: dict[tuple[str, str], ProtocolRecord] = {}
        self.sweeps: dict[tuple[str, str], SweepRecord] = {}
        self.capsules: dict[tuple[str, str], CapsuleRecord] = {}
        self.manuscript_syncs: list[dict[str, Any]] = []
        self.audit_logs: list[dict[str, Any]] = []
        self._seq = 100

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    @property
    def groups(self) -> GroupsPort:
        return self

    @property
    def runs_port(self) -> RunsPort:
        return self

    @property
    def analytics(self) -> ExperimentAnalyticsPort:
        return self

    @property
    def artifacts_port(self) -> ArtifactsPort:
        return self

    @property
    def governance(self) -> GovernancePort:
        return self

    def seed_experiment(self, space_id: str, exp: ExperimentSummary) -> ExperimentSummary:
        self.experiments_store[(space_id, exp.id)] = exp
        return exp

    def seed_run(self, space_id: str, run: RunSummaryRecord) -> RunSummaryRecord:
        self.runs_store[(space_id, run.id)] = run
        return run

    # --- GroupsPort ---
    async def list_experiments(
        self,
        space_id: str,
        *,
        include_deleted: bool = False,
        paper_ref_id: str | None = None,
    ) -> list[ExperimentSummary]:
        out: list[ExperimentSummary] = []
        for (sp, _), exp in self.experiments_store.items():
            if sp != space_id:
                continue
            if not include_deleted and exp.deleted_at:
                continue
            if paper_ref_id and exp.paper_ref_id != paper_ref_id:
                continue
            out.append(exp)
        return out

    async def get_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary:
        found = self.experiments_store.get((space_id, experiment_id))
        if found is None:
            raise ExperimentGatewayError(404, f"Experiment '{experiment_id}' not found")
        return found

    async def get_experiment_impact(self, space_id: str, experiment_id: str) -> dict[str, Any]:
        _ = await self.get_experiment(space_id, experiment_id)
        linked_runs = [
            r.id
            for (sp, _), r in self.runs_store.items()
            if sp == space_id and r.experiment_id == experiment_id
        ]
        return {
            "experimentId": experiment_id,
            "runCount": len(linked_runs),
            "manuscriptSyncCount": 1,
        }

    async def create_experiment(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> ExperimentSummary:
        exp = ExperimentSummary(
            id=str(payload.get("id") or self._next_id("exp")),
            code=str(payload.get("code") or ""),
            name=str(payload.get("name") or "Untitled"),
            domain=str(payload.get("domain") or "ai-ml"),
            hypothesis=str(payload.get("hypothesis") or ""),
            conclusion_status=str(payload.get("conclusionStatus") or "open"),
            conclusion_summary=str(payload.get("conclusionSummary") or ""),
            paper_ref_id=payload.get("paperRefId"),
            protocol_id=payload.get("protocolId"),
        )
        self.experiments_store[(space_id, exp.id)] = exp
        return exp

    async def update_experiment(
        self, space_id: str, experiment_id: str, payload: Mapping[str, Any]
    ) -> ExperimentSummary:
        cur = await self.get_experiment(space_id, experiment_id)
        merged = cur.model_dump(mode="json")
        key_map = {
            "code": "code",
            "name": "name",
            "domain": "domain",
            "hypothesis": "hypothesis",
            "conclusionStatus": "conclusion_status",
            "conclusionSummary": "conclusion_summary",
            "paperRefId": "paper_ref_id",
            "protocolId": "protocol_id",
        }
        for src, dst in key_map.items():
            if src in payload:
                merged[dst] = payload[src]
        updated = ExperimentSummary.model_validate(merged)
        self.experiments_store[(space_id, experiment_id)] = updated
        return updated

    async def soft_delete_experiment(self, space_id: str, experiment_id: str) -> dict[str, Any]:
        cur = await self.get_experiment(space_id, experiment_id)
        self.experiments_store[(space_id, experiment_id)] = cur.model_copy(
            update={"deleted_at": "2026-12-07T00:00:00Z"}
        )
        return {"deleted": True}

    async def restore_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary:
        cur = await self.get_experiment(space_id, experiment_id)
        restored = cur.model_copy(update={"deleted_at": None})
        self.experiments_store[(space_id, experiment_id)] = restored
        return restored

    async def search_library_papers(
        self, space_id: str, *, search: str | None = None
    ) -> list[dict[str, Any]]:
        del space_id
        q = (search or "").lower()
        papers = [{"id": "paper-1", "title": "Attention Is All You Need", "year": 2017}]
        return [p for p in papers if not q or q in str(p["title"]).lower()]

    async def search_work_items(
        self, space_id: str, *, search: str | None = None
    ) -> list[dict[str, Any]]:
        del space_id
        q = (search or "").lower()
        items = [{"id": "wi-1", "title": "Run multi-seed ablation"}]
        return [w for w in items if not q or q in str(w["title"]).lower()]

    async def list_work_item_links(
        self,
        space_id: str,
        *,
        work_item_id: str | None = None,
        entity_id: str | None = None,
    ) -> list[WorkItemLinkRecord]:
        return [
            lk
            for sp, lk in self.work_item_links
            if sp == space_id
            and (not work_item_id or lk.work_item_id == work_item_id)
            and (not entity_id or lk.entity_id == entity_id)
        ]

    async def create_work_item_link(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> WorkItemLinkRecord:
        rec = WorkItemLinkRecord(
            id=self._next_id("wlink"),
            work_item_id=str(payload["workItemId"]),
            entity_id=str(payload["entityId"]),
            experiment_id=payload.get("experimentId"),
            run_id=payload.get("runId"),
            title=str(payload.get("title") or ""),
        )
        self.work_item_links.append((space_id, rec))
        return rec

    async def delete_work_item_link(
        self, space_id: str, *, work_item_id: str, entity_id: str
    ) -> dict[str, Any]:
        self.work_item_links = [
            (sp, lk)
            for sp, lk in self.work_item_links
            if not (
                sp == space_id and lk.work_item_id == work_item_id and lk.entity_id == entity_id
            )
        ]
        return {"deleted": True}


class _RunsSubAdapter:
    def __init__(self, root: InMemoryFakeExperimentGateway) -> None:
        self._r = root

    async def list_runs(
        self, space_id: str, *, filters: Mapping[str, Any] | None = None
    ) -> list[RunSummaryRecord]:
        flt = filters or {}
        exp_id = flt.get("experimentId")
        status = flt.get("status")
        trashed = bool(flt.get("trashed", False))
        out: list[RunSummaryRecord] = []
        for (sp, _), run in self._r.runs_store.items():
            if sp != space_id:
                continue
            if bool(run.deleted_at) != trashed:
                continue
            if exp_id and run.experiment_id != exp_id:
                continue
            if status and run.status != status:
                continue
            out.append(run)
        return out

    async def get_run_facets(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> dict[str, Any]:
        runs = await self.list_runs(
            space_id, filters={"experimentId": experiment_id} if experiment_id else None
        )
        return {
            "statuses": sorted({r.status for r in runs}),
            "devices": sorted({r.device for r in runs if r.device}),
        }

    async def get_run(self, space_id: str, run_id: str) -> RunSummaryRecord:
        found = self._r.runs_store.get((space_id, run_id))
        if found is None:
            raise ExperimentGatewayError(404, f"Run '{run_id}' not found")
        return found

    async def create_run(self, space_id: str, payload: Mapping[str, Any]) -> RunSummaryRecord:
        run = RunSummaryRecord(
            id=str(payload.get("id") or self._r._next_id("run")),
            experiment_id=str(payload.get("experimentId") or ""),
            name=str(payload.get("name") or "run"),
            status=str(payload.get("status") or "running"),
            seed=payload.get("seed"),
            device=str(payload.get("device") or ""),
            tags=tuple(payload.get("tags") or ()),
            is_baseline=bool(payload.get("isBaseline", False)),
            is_sota=bool(payload.get("isSota", False)),
            starred=bool(payload.get("starred", False)),
            hyperparameters=dict(payload.get("hyperparameters") or {}),
            summary_metrics=dict(payload.get("summaryMetrics") or {}),
            git_commit=payload.get("gitCommit"),
        )
        self._r.runs_store[(space_id, run.id)] = run
        return run

    async def update_run(
        self, space_id: str, run_id: str, payload: Mapping[str, Any]
    ) -> RunSummaryRecord:
        cur = await self.get_run(space_id, run_id)
        if cur.is_frozen:
            raise ExperimentGatewayError(409, "Frozen runs cannot be modified")
        merged = cur.model_dump(mode="json")
        key_map = {
            "name": "name",
            "status": "status",
            "seed": "seed",
            "device": "device",
            "tags": "tags",
            "isBaseline": "is_baseline",
            "isSota": "is_sota",
            "starred": "starred",
            "hyperparameters": "hyperparameters",
            "summaryMetrics": "summary_metrics",
            "gitCommit": "git_commit",
        }
        for src, dst in key_map.items():
            if src in payload:
                merged[dst] = payload[src]
        updated = RunSummaryRecord.model_validate(merged)
        self._r.runs_store[(space_id, run_id)] = updated
        return updated

    async def clone_run(
        self, space_id: str, run_id: str, payload: Mapping[str, Any] | None = None
    ) -> RunSummaryRecord:
        src = await self.get_run(space_id, run_id)
        name = str((payload or {}).get("name") or f"{src.name}-clone")
        cloned = src.model_copy(
            update={"id": self._r._next_id("run"), "name": name, "is_frozen": False}
        )
        self._r.runs_store[(space_id, cloned.id)] = cloned
        return cloned

    async def get_runs_impact(self, space_id: str, run_ids: Sequence[str]) -> dict[str, Any]:
        del space_id
        return {"runIds": list(run_ids), "capsuleCount": 0, "manuscriptSyncCount": 1}

    async def freeze_run(
        self, space_id: str, run_id: str, *, reason: str | None = None
    ) -> RunSummaryRecord:
        del reason
        cur = await self.get_run(space_id, run_id)
        frozen = cur.model_copy(update={"is_frozen": True, "frozen_at": "2026-12-07T00:00:00Z"})
        self._r.runs_store[(space_id, run_id)] = frozen
        return frozen

    async def soft_delete_run(self, space_id: str, run_id: str) -> dict[str, Any]:
        cur = await self.get_run(space_id, run_id)
        self._r.runs_store[(space_id, run_id)] = cur.model_copy(
            update={"deleted_at": "2026-12-07T00:00:00Z"}
        )
        return {"deleted": True}

    async def restore_run(self, space_id: str, run_id: str) -> RunSummaryRecord:
        cur = await self.get_run(space_id, run_id)
        restored = cur.model_copy(update={"deleted_at": None})
        self._r.runs_store[(space_id, run_id)] = restored
        return restored

    async def get_run_metrics(
        self, space_id: str, run_id: str, *, key: str | None = None, max_points: int = 500
    ) -> dict[str, Any]:
        pts = self._r.run_metrics.get((space_id, run_id), [])
        if key:
            pts = [p for p in pts if p.get("key") == key]
        return {"points": pts[:max_points]}

    async def append_run_metrics(
        self, space_id: str, run_id: str, points: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        bucket = self._r.run_metrics.setdefault((space_id, run_id), [])
        bucket.extend(dict(pt) for pt in points)
        return {"appended": len(points)}

    async def get_run_logs(
        self,
        space_id: str,
        run_id: str,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        entries = self._r.run_logs.get((space_id, run_id), [])
        if level:
            entries = [e for e in entries if e.get("level") == level]
        if search:
            entries = [e for e in entries if search.lower() in str(e.get("message", "")).lower()]
        return {"entries": entries[:limit]}

    async def append_run_logs(
        self, space_id: str, run_id: str, entries: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        bucket = self._r.run_logs.setdefault((space_id, run_id), [])
        bucket.extend(dict(e) for e in entries)
        return {"appended": len(entries)}

    async def get_run_evaluations(
        self,
        space_id: str,
        run_id: str,
        *,
        kind: str | None = None,
        key: str | None = None,
        step: int | None = None,
    ) -> list[dict[str, Any]]:
        del key, step
        evals = self._r.run_evals.get(
            (space_id, run_id), [{"kind": "confusion_matrix", "accuracy": 0.94}]
        )
        return [e for e in evals if not kind or e.get("kind") == kind]


class _ArtifactsSubAdapter:
    def __init__(self, root: InMemoryFakeExperimentGateway) -> None:
        self._r = root

    async def list_artifacts(
        self, space_id: str, *, kind: str | None = None
    ) -> list[ArtifactRecord]:
        return [
            a
            for (sp, _), a in self._r.artifacts_store.items()
            if sp == space_id and (not kind or a.kind == kind)
        ]

    async def get_artifact(self, space_id: str, artifact_id: str) -> dict[str, Any]:
        art = self._r.artifacts_store.get((space_id, artifact_id))
        if art is None:
            raise ExperimentGatewayError(404, f"Artifact '{artifact_id}' not found")
        return art.model_dump(mode="json")

    async def create_artifact(self, space_id: str, payload: Mapping[str, Any]) -> ArtifactRecord:
        art = ArtifactRecord(
            id=self._r._next_id("art"),
            kind=str(payload.get("kind") or "output"),
            name=str(payload.get("name") or "artifact"),
            version=str(payload.get("version") or "v1"),
            stage=str(payload.get("stage") or "staging"),
            format=str(payload.get("format") or ""),
            size_bytes=payload.get("sizeBytes"),
            sha256=payload.get("sha256"),
        )
        self._r.artifacts_store[(space_id, art.id)] = art
        return art

    async def update_artifact_stage(
        self, space_id: str, artifact_id: str, *, stage: str
    ) -> ArtifactRecord:
        art = self._r.artifacts_store.get((space_id, artifact_id))
        if art is None:
            raise ExperimentGatewayError(404, f"Artifact '{artifact_id}' not found")
        updated = art.model_copy(update={"stage": stage})
        self._r.artifacts_store[(space_id, artifact_id)] = updated
        return updated

    async def soft_delete_artifact(self, space_id: str, artifact_id: str) -> dict[str, Any]:
        self._r.artifacts_store.pop((space_id, artifact_id), None)
        return {"deleted": True}

    async def link_artifact_to_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> dict[str, Any]:
        entry = {"spaceId": space_id, "artifactId": artifact_id, "runId": run_id, "role": role}
        self._r.artifact_links.append(entry)
        return {"linked": True}

    async def unlink_artifact_from_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> dict[str, Any]:
        self._r.artifact_links = [
            lk
            for lk in self._r.artifact_links
            if not (
                lk["spaceId"] == space_id
                and lk["artifactId"] == artifact_id
                and lk["runId"] == run_id
                and lk["role"] == role
            )
        ]
        return {"unlinked": True}


class FakeExperimentGateway(InMemoryFakeExperimentGateway):
    """Complete `ExperimentGateway` fake wiring Runs, Analytics, Artifacts, and Governance."""

    def __init__(self) -> None:
        super().__init__()
        self._runs_sub = _RunsSubAdapter(self)
        self._artifacts_sub = _ArtifactsSubAdapter(self)

    @property
    def runs(self) -> RunsPort:
        return self._runs_sub

    @property
    def artifacts(self) -> ArtifactsPort:
        return self._artifacts_sub

    # --- ExperimentAnalyticsPort ---
    async def compare_runs(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        run_ids = list(payload.get("runIds") or ())
        vals = [
            float(self.runs_store[(space_id, rid)].summary_metrics.get("accuracy", 0.0))
            for rid in run_ids
            if (space_id, rid) in self.runs_store
        ]
        mean = round(sum(vals) / len(vals), 4) if vals else 0.0
        return {
            "runCount": len(run_ids),
            "welford": {"accuracy": {"mean": mean, "std": 0.0082, "ci95": 0.0161}},
            "ablationDelta": {"accuracy": 0.0315},
            "paretoFrontier": run_ids[:1],
        }

    async def get_metrics_matrix(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        return {"runIds": list(payload.get("runIds") or ()), "steps": [0, 100, 200]}

    async def analyze_power_tost(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        return {
            "metricKey": payload.get("metricKey"),
            "achievedPower": 0.91,
            "tostEquivalent": False,
            "pValue": 0.0042,
        }

    async def analyze_rliable(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        return {
            "metricKey": payload.get("metricKey"),
            "iqm": 0.9412,
            "optimalityGap": 0.0588,
            "probabilityOfImprovement": 0.87,
        }

    async def compare_eval_samples(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        del space_id
        return {
            "baselineRunId": payload.get("baselineRunId"),
            "candidateRunId": payload.get("candidateRunId"),
            "improvedCount": 18,
            "regressedCount": 3,
        }

    async def export_latex_table(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        run_ids = list(payload.get("runIds") or ())
        style = payload.get("style", "booktabs")
        latex = (
            "\\begin{table}[t]\n\\centering\n"
            f"% style={style}\n"
            "\\begin{tabular}{lcc}\\toprule\n"
            "Method & Accuracy \\\\\\midrule\n"
            "Proposed & \\textbf{94.12 $\\pm$ 0.82} \\\\\\bottomrule\n"
            "\\end{tabular}\n\\end{table}"
        )
        return {"latex": latex, "runCount": len(run_ids)}

    async def export_figure(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        fmt = payload.get("format", "pgfplots")
        return {"format": fmt, "content": f"% {fmt} figure for {payload.get('metricKey')}"}

    async def export_macros(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        return {
            "latex": "\\newcommand{\\BestAccuracy}{94.12\\%}",
            "runCount": len(payload.get("runIds") or ()),
        }

    async def list_manuscript_syncs(
        self,
        space_id: str,
        *,
        page_id: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        del space_id, experiment_id, run_id
        items = self.manuscript_syncs or [
            {
                "id": "sync-1",
                "pageId": page_id or "page-1",
                "targetFilePath": "tables/main.tex",
                "isStale": True,
            }
        ]
        return [s for s in items if not page_id or s.get("pageId") == page_id]

    async def sync_table_to_page(self, space_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        del space_id
        rec = {
            "synced": True,
            "kind": "table",
            "pageId": payload.get("pageId"),
            "path": payload.get("targetFilePath"),
        }
        self.manuscript_syncs.append(rec)
        return rec

    async def sync_figure_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        del space_id
        return {"synced": True, "kind": "figure", "pageId": payload.get("pageId")}

    async def sync_macros_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        del space_id
        return {"synced": True, "kind": "macros", "pageId": payload.get("pageId")}

    async def sync_all_page_artifacts(self, space_id: str, *, page_id: str) -> dict[str, Any]:
        del space_id
        return {"synced": True, "kind": "all", "pageId": page_id, "refreshedCount": 2}

    # --- GovernancePort ---
    async def list_protocols(self, space_id: str) -> list[ProtocolRecord]:
        return [p for (sp, _), p in self.protocols.items() if sp == space_id]

    async def create_protocol(self, space_id: str, payload: Mapping[str, Any]) -> ProtocolRecord:
        steps = tuple(ProtocolStepRecord.model_validate(s) for s in (payload.get("steps") or ()))
        prot = ProtocolRecord(
            id=self._next_id("prot"),
            code=str(payload.get("code") or ""),
            title=str(payload.get("title") or "Protocol"),
            version=str(payload.get("version") or "1.0"),
            doi=payload.get("doi"),
            abstract=str(payload.get("abstract") or ""),
            steps=steps,
        )
        self.protocols[(space_id, prot.id)] = prot
        return prot

    async def update_protocol_steps(
        self, space_id: str, protocol_id: str, steps: Sequence[Mapping[str, Any]]
    ) -> ProtocolRecord:
        cur = self.protocols.get((space_id, protocol_id))
        if cur is None:
            raise ExperimentGatewayError(404, f"Protocol '{protocol_id}' not found")
        parsed = tuple(ProtocolStepRecord.model_validate(dict(s)) for s in steps)
        updated = cur.model_copy(update={"steps": parsed})
        self.protocols[(space_id, protocol_id)] = updated
        return updated

    async def delete_protocol(self, space_id: str, protocol_id: str) -> dict[str, Any]:
        self.protocols.pop((space_id, protocol_id), None)
        return {"deleted": True}

    async def list_sweeps(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> list[SweepRecord]:
        return [
            s
            for (sp, _), s in self.sweeps.items()
            if sp == space_id and (not experiment_id or s.experiment_id == experiment_id)
        ]

    async def create_sweep(self, space_id: str, payload: Mapping[str, Any]) -> SweepRecord:
        sw = SweepRecord(
            id=self._next_id("sw"),
            experiment_id=str(payload.get("experimentId") or ""),
            name=str(payload.get("name") or "Sweep"),
            method=str(payload.get("method") or "bayesian"),
            status="active",
            objective_key=str(payload.get("objectiveKey") or "val/loss"),
            objective_direction=str(payload.get("objectiveDirection") or "minimize"),
            max_trials=payload.get("maxTrials"),
            search_space=dict(payload.get("searchSpace") or {}),
        )
        self.sweeps[(space_id, sw.id)] = sw
        return sw

    async def ask_sweep_trial(
        self, space_id: str, sweep_id: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        del space_id, payload
        return {"sweepId": sweep_id, "suggestedParams": {"lr": 3e-4, "weight_decay": 0.01}}

    async def get_sweep_analysis(self, space_id: str, sweep_id: str) -> dict[str, Any]:
        del space_id
        return {"sweepId": sweep_id, "parameterImportance": {"lr": 0.74, "weight_decay": 0.26}}

    async def update_sweep(
        self, space_id: str, sweep_id: str, payload: Mapping[str, Any]
    ) -> SweepRecord:
        cur = self.sweeps.get((space_id, sweep_id))
        if cur is None:
            raise ExperimentGatewayError(404, f"Sweep '{sweep_id}' not found")
        updated = cur.model_copy(
            update={
                "name": str(payload.get("name", cur.name)),
                "status": str(payload.get("status", cur.status)),
                "max_trials": payload.get("maxTrials", cur.max_trials),
            }
        )
        self.sweeps[(space_id, sweep_id)] = updated
        return updated

    async def delete_sweep(self, space_id: str, sweep_id: str) -> dict[str, Any]:
        self.sweeps.pop((space_id, sweep_id), None)
        return {"deleted": True}

    async def list_capsules(
        self, space_id: str, *, run_id: str | None = None
    ) -> list[CapsuleRecord]:
        return [
            c
            for (sp, _), c in self.capsules.items()
            if sp == space_id and (not run_id or c.run_id == run_id)
        ]

    async def get_capsule_bundle(self, space_id: str, capsule_id: str) -> dict[str, Any]:
        del space_id
        return {
            "capsuleId": capsule_id,
            "roCrateVersion": "1.1",
            "files": ["Dockerfile", "uv.lock"],
        }

    async def create_capsule(self, space_id: str, payload: Mapping[str, Any]) -> CapsuleRecord:
        run_id = str(payload.get("runId") or "")
        if payload.get("freezeSourceRun") and (space_id, run_id) in self.runs_store:
            await self.runs.freeze_run(space_id, run_id, reason="capsule creation")
        cap = CapsuleRecord(
            id=self._next_id("cap"),
            run_id=run_id,
            name=str(payload.get("name") or "Capsule"),
            docker_digest=payload.get("dockerDigest"),
            base_image=payload.get("baseImage"),
            python_version=payload.get("pythonVersion"),
            repro_command=payload.get("reproCommand"),
        )
        self.capsules[(space_id, cap.id)] = cap
        return cap

    async def attest_capsule(
        self, space_id: str, capsule_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        cur = self.capsules.get((space_id, capsule_id))
        if cur is not None:
            self.capsules[(space_id, capsule_id)] = cur.model_copy(
                update={"attestation_status": "verified", "attested_at": "2026-12-07T00:00:00Z"}
            )
        return {
            "capsuleId": capsule_id,
            "verified": True,
            "observedMetrics": payload.get("observedMetrics"),
        }

    async def delete_capsule(self, space_id: str, capsule_id: str) -> dict[str, Any]:
        self.capsules.pop((space_id, capsule_id), None)
        return {"deleted": True}

    async def list_audit_logs(
        self, space_id: str, *, entity_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        del space_id
        logs = self.audit_logs or [{"action": "run.freeze", "entityId": entity_id or "run-1"}]
        return logs[:limit]
