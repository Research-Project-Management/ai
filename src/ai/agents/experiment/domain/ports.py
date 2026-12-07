"""Abstract gateway ports for `experiment_agent` (Ring 0 — Domain Core, zero adapter imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from ai.agents.experiment.domain.models import (
    ArtifactRecord,
    CapsuleRecord,
    ExperimentSummary,
    ProtocolRecord,
    RunSummaryRecord,
    SweepRecord,
    WorkItemLinkRecord,
)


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

    async def get_experiment_impact(self, space_id: str, experiment_id: str) -> dict[str, Any]: ...

    async def create_experiment(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> ExperimentSummary: ...

    async def update_experiment(
        self, space_id: str, experiment_id: str, payload: Mapping[str, Any]
    ) -> ExperimentSummary: ...

    async def soft_delete_experiment(
        self, space_id: str, experiment_id: str
    ) -> dict[str, Any]: ...

    async def restore_experiment(self, space_id: str, experiment_id: str) -> ExperimentSummary: ...

    async def search_library_papers(
        self, space_id: str, *, search: str | None = None
    ) -> list[dict[str, Any]]: ...

    async def search_work_items(
        self, space_id: str, *, search: str | None = None
    ) -> list[dict[str, Any]]: ...

    async def list_work_item_links(
        self,
        space_id: str,
        *,
        work_item_id: str | None = None,
        entity_id: str | None = None,
    ) -> list[WorkItemLinkRecord]: ...

    async def create_work_item_link(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> WorkItemLinkRecord: ...

    async def delete_work_item_link(
        self, space_id: str, *, work_item_id: str, entity_id: str
    ) -> dict[str, Any]: ...


class RunsPort(Protocol):
    """Port for querying, inspecting, logging, and governing experiment runs."""

    async def list_runs(
        self, space_id: str, *, filters: Mapping[str, Any] | None = None
    ) -> list[RunSummaryRecord]: ...

    async def get_run_facets(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> dict[str, Any]: ...

    async def get_run(self, space_id: str, run_id: str) -> RunSummaryRecord: ...

    async def create_run(self, space_id: str, payload: Mapping[str, Any]) -> RunSummaryRecord: ...

    async def update_run(
        self, space_id: str, run_id: str, payload: Mapping[str, Any]
    ) -> RunSummaryRecord: ...

    async def clone_run(
        self, space_id: str, run_id: str, payload: Mapping[str, Any] | None = None
    ) -> RunSummaryRecord: ...

    async def get_runs_impact(
        self, space_id: str, run_ids: Sequence[str]
    ) -> dict[str, Any]: ...

    async def freeze_run(
        self, space_id: str, run_id: str, *, reason: str | None = None
    ) -> RunSummaryRecord: ...

    async def soft_delete_run(self, space_id: str, run_id: str) -> dict[str, Any]: ...

    async def restore_run(self, space_id: str, run_id: str) -> RunSummaryRecord: ...

    async def get_run_metrics(
        self,
        space_id: str,
        run_id: str,
        *,
        key: str | None = None,
        max_points: int = 500,
    ) -> dict[str, Any]: ...

    async def append_run_metrics(
        self, space_id: str, run_id: str, points: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]: ...

    async def get_run_logs(
        self,
        space_id: str,
        run_id: str,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]: ...

    async def append_run_logs(
        self, space_id: str, run_id: str, entries: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]: ...

    async def get_run_evaluations(
        self,
        space_id: str,
        run_id: str,
        *,
        kind: str | None = None,
        key: str | None = None,
        step: int | None = None,
    ) -> list[dict[str, Any]]: ...


class ExperimentAnalyticsPort(Protocol):
    """Port for deterministic multi-seed statistics, rigor tests, LaTeX exports, and page sync."""

    async def compare_runs(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def get_metrics_matrix(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def analyze_power_tost(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def analyze_rliable(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def compare_eval_samples(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def export_latex_table(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def export_figure(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def export_macros(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def list_manuscript_syncs(
        self,
        space_id: str,
        *,
        page_id: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]: ...

    async def sync_table_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def sync_figure_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def sync_macros_to_page(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def sync_all_page_artifacts(
        self, space_id: str, *, page_id: str
    ) -> dict[str, Any]: ...


class ArtifactsPort(Protocol):
    """Port for versioned experiment artifacts and input/output run lineage."""

    async def list_artifacts(
        self, space_id: str, *, kind: str | None = None
    ) -> list[ArtifactRecord]: ...

    async def get_artifact(self, space_id: str, artifact_id: str) -> dict[str, Any]: ...

    async def create_artifact(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> ArtifactRecord: ...

    async def update_artifact_stage(
        self, space_id: str, artifact_id: str, *, stage: str
    ) -> ArtifactRecord: ...

    async def soft_delete_artifact(
        self, space_id: str, artifact_id: str
    ) -> dict[str, Any]: ...

    async def link_artifact_to_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> dict[str, Any]: ...

    async def unlink_artifact_from_run(
        self, space_id: str, artifact_id: str, *, run_id: str, role: str
    ) -> dict[str, Any]: ...


class GovernancePort(Protocol):
    """Port for protocols, hyperparameter sweeps, reproducibility capsules, and audit logs."""

    async def list_protocols(self, space_id: str) -> list[ProtocolRecord]: ...

    async def create_protocol(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> ProtocolRecord: ...

    async def update_protocol_steps(
        self, space_id: str, protocol_id: str, steps: Sequence[Mapping[str, Any]]
    ) -> ProtocolRecord: ...

    async def delete_protocol(self, space_id: str, protocol_id: str) -> dict[str, Any]: ...

    async def list_sweeps(
        self, space_id: str, *, experiment_id: str | None = None
    ) -> list[SweepRecord]: ...

    async def create_sweep(self, space_id: str, payload: Mapping[str, Any]) -> SweepRecord: ...

    async def ask_sweep_trial(
        self, space_id: str, sweep_id: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]: ...

    async def get_sweep_analysis(self, space_id: str, sweep_id: str) -> dict[str, Any]: ...

    async def update_sweep(
        self, space_id: str, sweep_id: str, payload: Mapping[str, Any]
    ) -> SweepRecord: ...

    async def delete_sweep(self, space_id: str, sweep_id: str) -> dict[str, Any]: ...

    async def list_capsules(
        self, space_id: str, *, run_id: str | None = None
    ) -> list[CapsuleRecord]: ...

    async def get_capsule_bundle(self, space_id: str, capsule_id: str) -> dict[str, Any]: ...

    async def create_capsule(
        self, space_id: str, payload: Mapping[str, Any]
    ) -> CapsuleRecord: ...

    async def attest_capsule(
        self, space_id: str, capsule_id: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def delete_capsule(self, space_id: str, capsule_id: str) -> dict[str, Any]: ...

    async def list_audit_logs(
        self, space_id: str, *, entity_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]: ...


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
