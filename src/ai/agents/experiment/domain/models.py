"""Immutable domain entities and value objects for `experiment_agent` (Ring 0 — Domain Core)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ExperimentScopeType = Literal["personal", "project"]
AcmDomain = Literal[
    "ai-ml",
    "systems",
    "networks",
    "databases",
    "security",
    "software-eng",
]
ConclusionStatus = Literal["open", "validated", "refuted", "inconclusive"]
RunStatus = Literal["running", "completed", "failed", "cancelled"]
ArtifactKind = Literal["dataset", "checkpoint", "notebook", "output"]
ArtifactStage = Literal["staging", "production", "archived"]
ArtifactRole = Literal["input", "output"]
EvaluationKind = Literal[
    "confusion_matrix",
    "pr_curve",
    "roc_curve",
    "calibration",
    "histogram",
    "media_step",
    "eval_samples",
]
SweepMethod = Literal["grid", "random", "bayesian", "manual"]
SweepStatus = Literal["active", "paused", "completed"]
MetricDirection = Literal["maximize", "minimize"]
LatexTableStyle = Literal["booktabs", "ieee", "plain"]
FigureFormat = Literal["pgfplots", "svg"]


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        return ()
    return tuple(str(item).strip() for item in value if isinstance(item, str) and item.strip())


def _coerce_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


class ExperimentScope(BaseModel):
    """Resolved dual-space access context (`personal` vs `project`) for an experiment turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    space_id: str = Field(..., min_length=1)
    space_type: ExperimentScopeType
    user_id: str = ""

class ActiveExperimentsUIContext(BaseModel):
    """Sanitized frontend `context.experiments` snapshot attached by the Experiments view."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_view: str = ""
    selected_group_id: str | None = None
    active_run_id: str | None = None
    selected_run_ids: tuple[str, ...] = ()

    @field_validator("selected_run_ids", mode="before")
    @classmethod
    def _validate_run_ids(cls, value: Any) -> tuple[str, ...]:
        return _coerce_str_tuple(value)


class ExperimentSummary(BaseModel):
    """Experiment group record tracking hypothesis, ACM domain, protocol, and conclusion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    code: str = ""
    name: str
    domain: str = "ai-ml"
    hypothesis: str = ""
    conclusion_status: str = "open"
    conclusion_summary: str = ""
    paper_ref_id: str | None = None
    protocol_id: str | None = None
    run_count: int = 0
    deleted_at: str | None = None
    updated_at: str | None = None

    @field_validator("hypothesis", "conclusion_summary", "code", "domain", mode="before")
    @classmethod
    def _none_to_empty(cls, value: Any) -> str:
        return str(value) if value is not None else ""


class RunSummaryRecord(BaseModel):
    """Experiment trial/run summary with hyperparameters, summary metrics, and lifecycle flags."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    experiment_id: str = ""
    sweep_id: str | None = None
    name: str
    status: str = "running"
    seed: int | None = None
    device: str = ""
    tags: tuple[str, ...] = ()
    is_baseline: bool = False
    is_sota: bool = False
    is_frozen: bool = False
    frozen_at: str | None = None
    starred: bool = False
    stalled: bool = False
    duration_ms: int | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    git_commit: str | None = None
    deleted_at: str | None = None
    created_at: str | None = None

    @field_validator("tags", mode="before")
    @classmethod
    def _validate_tags(cls, value: Any) -> tuple[str, ...]:
        return _coerce_str_tuple(value)

    @field_validator("hyperparameters", "summary_metrics", mode="before")
    @classmethod
    def _validate_dicts(cls, value: Any) -> dict[str, Any]:
        return _coerce_dict(value)

    @field_validator("device", "experiment_id", "status", mode="before")
    @classmethod
    def _coerce_strings(cls, value: Any) -> str:
        return str(value) if value is not None else ""


class ArtifactRecord(BaseModel):
    """Versioned CAS artifact (`dataset`, `checkpoint`, `notebook`, `output`) and lifecycle stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: str = "output"
    name: str
    version: str = "v1"
    stage: str = "staging"
    format: str = ""
    size_bytes: int | None = None
    sha256: str | None = None
    file_node_id: str | None = None
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("description", "format", "version", "stage", "kind", mode="before")
    @classmethod
    def _clean_str(cls, value: Any) -> str:
        return str(value) if value is not None else ""

    @field_validator("metadata", mode="before")
    @classmethod
    def _clean_meta(cls, value: Any) -> dict[str, Any]:
        return _coerce_dict(value)


class ProtocolStepRecord(BaseModel):
    """Single executable or verifiable step within an experimental protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order: int = 1
    title: str
    instruction: str = ""
    verification: str | None = None
    completed: bool = False


class ProtocolRecord(BaseModel):
    """Experimental protocol specifying ordered steps, version, and optional DOI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    code: str = ""
    title: str
    version: str = "1.0"
    doi: str | None = None
    abstract: str = ""
    steps: tuple[ProtocolStepRecord, ...] = ()

    @field_validator("code", "version", "abstract", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        return str(value) if value is not None else ""


class SweepRecord(BaseModel):
    """Hyperparameter sweep configuration and trial progression state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    experiment_id: str = ""
    name: str
    method: str = "random"
    status: str = "active"
    objective_key: str = "loss"
    objective_direction: str = "minimize"
    max_trials: int | None = None
    trial_count: int = 0
    search_space: dict[str, Any] = Field(default_factory=dict)

    @field_validator("search_space", mode="before")
    @classmethod
    def _clean_space(cls, value: Any) -> dict[str, Any]:
        return _coerce_dict(value)


class CapsuleRecord(BaseModel):
    """Reproducibility capsule capturing container/environment provenance and attestation state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    run_id: str = ""
    name: str
    docker_digest: str | None = None
    base_image: str | None = None
    python_version: str | None = None
    cuda_version: str | None = None
    repro_command: str | None = None
    attested_at: str | None = None
    attestation_status: str | None = None


class WorkItemLinkRecord(BaseModel):
    """Cross-module link connecting an experiment or run to a project work item."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = ""
    work_item_id: str
    entity_id: str
    experiment_id: str | None = None
    run_id: str | None = None
    title: str = ""


class ExperimentContextSnapshot(BaseModel):
    """Hydrated space snapshot injected into `experiment_agent` planner & synthesizer prompts."""

    model_config = ConfigDict(frozen=True)

    scope: ExperimentScope
    ui_context: ActiveExperimentsUIContext
    experiments: tuple[ExperimentSummary, ...] = ()
    active_experiment: ExperimentSummary | None = None
    runs: tuple[RunSummaryRecord, ...] = ()
    active_run: RunSummaryRecord | None = None
