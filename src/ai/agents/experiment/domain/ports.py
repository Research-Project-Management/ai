"""Abstract gateway ports for `experiment_agent` (Ring 0 — Domain Core, zero adapter imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from ai.agents.experiment.domain.models import (
    ArtifactRecord,
    CapsuleRecord,
    ExperimentSummary,
    ProtocolRecord,
    RunSummaryRecord,
    SweepRecord,
    WorkItemLinkRecord,
)

type JsonObject = dict[str, object]
type JsonMapping = Mapping[str, object]


class ExperimentGatewayError(RuntimeError):
    """Structured domain error raised when a Flux Experiments backend call fails."""

    def __init__(self, status_code: int | None, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class GroupsPort(Protocol):
    """Port for experiment group CRUD, impact checks, and cross-module links."""

    async def list_experiments(
        self,
        space_id: str,
        *,
        include_deleted: bool = False,
        paper_ref_id: str | None = None,
    ) -> list[ExperimentSummary]: ...

    async def get_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary: ...

    async def get_experiment_impact(self, space_id: str, experiment_id: str) -> JsonObject: ...

    async def create_experiment(self, space_id: str, payload: JsonMapping) -> ExperimentSummary: ...

    async def update_experiment(
        self, space_id: str, experiment_id: str, payload: JsonMapping
    ) -> ExperimentSummary: ...

    async def soft_delete_experiment(self, space_id: str, experiment_id: str) -> JsonObject: ...

    async def restore_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary: ...

    async def search_library_papers(
        self, space_id: str, *, search: str | None = None
    ) -> list[JsonObject]: ...

    async def search_work_items(
        self, space_id: str, *, search: str | None = None
    ) -> list[JsonObject]: ...

    async def list_work_item_links(
        self,
        space_id: str,
        *,
        work_item_id: str | None = None,
        entity_id: str | None = None,
    ) -> list[WorkItemLinkRecord]: ...

    async def create_work_item_link(
        self, space_id: str, payload: JsonMapping
    ) -> WorkItemLinkRecord: ...

    async def delete_work_item_link(
        self, space_id: str, *, work_item_id: str, entity_id: str
    ) -> JsonObject: ...


class RunsPort(Protocol):
    """Port for querying, inspecting, logging, and governing experiment runs."""

    async def list_runs(
        self, space_id: str, *, filters: JsonMapping | None = None
    ) -> list[RunSummaryRecord]: ...

    async def get_run_facets(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> JsonObject: ...

    async def get_run(self, space_id: str, run_id: str) -> RunSummaryRecord: ...

    async def create_run(self, space_id: str, payload: JsonMapping) -> RunSummaryRecord: ...

    async def update_run(
        self, space_id: str, run_id: str, payload: JsonMapping
    ) -> RunSummaryRecord: ...

    async def clone_run(
        self, space_id: str, run_id: str, payload: JsonMapping | None = None
    ) -> RunSummaryRecord: ...

    async def get_runs_impact(self, space_id: str, run_ids: Sequence[str]) -> JsonObject: ...

    async def freeze_run(
        self, space_id: str, run_id: str, *, reason: str | None = None
    ) -> RunSummaryRecord: ...

    async def soft_delete_run(self, space_id: str, run_id: str) -> JsonObject: ...

    async def restore_run(self, space_id: str, run_id: str) -> RunSummaryRecord: ...

    async def get_run_metrics(
        self,
        space_id: str,
        run_id: str,
        *,
        key: str | None = None,
        max_points: int = 500,
    ) -> JsonObject: ...

    async def append_run_metrics(
        self, space_id: str, run_id: str, points: Sequence[JsonMapping]
    ) -> JsonObject: ...

    async def get_run_logs(
        self,
        space_id: str,
        run_id: str,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> JsonObject: ...

    async def append_run_logs(
        self, space_id: str, run_id: str, entries: Sequence[JsonMapping]
    ) -> JsonObject: ...

    async def get_run_evaluations(
        self,
        space_id: str,
        run_id: str,
        *,
        kind: str | None = None,
        key: str | None = None,
        step: int | None = None,
    ) -> list[JsonObject]: ...


class ExperimentAnalyticsPort(Protocol):
    """Port for deterministic multi-seed statistics, rigor tests, LaTeX exports, and page sync."""

    async def compare_runs(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def get_metrics_matrix(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def analyze_power_tost(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def analyze_rliable(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def compare_eval_samples(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def export_latex_table(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def export_figure(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def export_macros(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def list_page_syncs(
        self,
        space_id: str,
        *,
        page_id: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> list[JsonObject]: ...

    async def sync_table_to_page(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def sync_figure_to_page(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def sync_macros_to_page(self, space_id: str, payload: JsonMapping) -> JsonObject: ...

    async def sync_all_page_artifacts(self, space_id: str, *, page_id: str) -> JsonObject: ...


class ArtifactsPort(Protocol):
    """Port for versioned experiment artifacts and input/output run lineage."""

    async def list_artifacts(
        self, space_id: str, *, kind: str | None = None
    ) -> list[ArtifactRecord]: ...

    async def get_artifact(self, space_id: str, artifact_id: str) -> JsonObject: ...

    async def create_artifact(self, space_id: str, payload: JsonMapping) -> ArtifactRecord: ...

    async def update_artifact_stage(
        self, space_id: str, artifact_id: str, *, stage: str
    ) -> ArtifactRecord: ...

    async def soft_delete_artifact(self, space_id: str, artifact_id: str) -> JsonObject: ...

    async def link_artifact_to_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> JsonObject: ...

    async def unlink_artifact_from_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> JsonObject: ...


class GovernancePort(Protocol):
    """Port for protocols, hyperparameter sweeps, reproducibility capsules, and audit logs."""

    async def list_protocols(self, space_id: str) -> list[ProtocolRecord]: ...

    async def create_protocol(self, space_id: str, payload: JsonMapping) -> ProtocolRecord: ...

    async def update_protocol_steps(
        self, space_id: str, protocol_id: str, steps: Sequence[JsonMapping]
    ) -> ProtocolRecord: ...

    async def delete_protocol(self, space_id: str, protocol_id: str) -> JsonObject: ...

    async def list_sweeps(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> list[SweepRecord]: ...

    async def create_sweep(self, space_id: str, payload: JsonMapping) -> SweepRecord: ...

    async def ask_sweep_trial(
        self, space_id: str, sweep_id: str, payload: JsonMapping | None = None
    ) -> JsonObject: ...

    async def get_sweep_analysis(self, space_id: str, sweep_id: str) -> JsonObject: ...

    async def update_sweep(
        self, space_id: str, sweep_id: str, payload: JsonMapping
    ) -> SweepRecord: ...

    async def delete_sweep(self, space_id: str, sweep_id: str) -> JsonObject: ...

    async def list_capsules(
        self, space_id: str, *, run_id: str | None = None
    ) -> list[CapsuleRecord]: ...

    async def get_capsule_bundle(self, space_id: str, capsule_id: str) -> JsonObject: ...

    async def create_capsule(self, space_id: str, payload: JsonMapping) -> CapsuleRecord: ...

    async def attest_capsule(
        self, space_id: str, capsule_id: str, payload: JsonMapping
    ) -> JsonObject: ...

    async def delete_capsule(self, space_id: str, capsule_id: str) -> JsonObject: ...

    async def list_audit_logs(
        self, space_id: str, *, entity_id: str | None = None, limit: int = 50
    ) -> list[JsonObject]: ...


class ExperimentGateway(Protocol):
    """Aggregate domain port grouping the 5 cohesive Experiments sub-ports."""

    @property
    def groups(self) -> GroupsPort: ...

    @property
    def runs(self) -> RunsPort: ...

    @property
    def analytics(self) -> ExperimentAnalyticsPort: ...

    @property
    def artifacts(self) -> ArtifactsPort: ...

    @property
    def governance(self) -> GovernancePort: ...
