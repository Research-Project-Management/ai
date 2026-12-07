"""Immutable domain entities and value objects for `experiment_agent` (Ring 0 — Domain Core)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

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

    model_config = ConfigDict(frozen=True, extra="ignore")

    space_id: str = ""
    effective_space_id: str = "personal"
    scope_type: ExperimentScopeType = "personal"
    project_id: str | None = None
    user_id: str = ""


class ActiveExperimentsUIContext(BaseModel):
    """Sanitized frontend `context.experiments` snapshot attached by the Experiments workspace."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    active_view: str = Field(
        default="",
        validation_alias=AliasChoices("active_view", "activeView"),
    )
    selected_group_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("selected_group_id", "selectedGroupId"),
    )
    active_run_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("active_run_id", "activeRunId"),
    )
    selected_run_ids: tuple[str, ...] = Field(
        default=(),
        validation_alias=AliasChoices("selected_run_ids", "selectedRunIds"),
    )

    @field_validator("selected_run_ids", mode="before")
    @classmethod
    def _validate_run_ids(cls, value: Any) -> tuple[str, ...]:
        return _coerce_str_tuple(value)


class ExperimentSummary(BaseModel):
    """Experiment group record tracking hypothesis, ACM domain, protocol, and conclusion."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str
    code: str = ""
    name: str
    domain: str = "ai-ml"
    hypothesis: str = ""
    conclusion_status: str = Field(
        default="open",
        validation_alias=AliasChoices("conclusion_status", "conclusionStatus"),
    )
    conclusion_summary: str = Field(
        default="",
        validation_alias=AliasChoices("conclusion_summary", "conclusionSummary"),
    )
    paper_ref_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("paper_ref_id", "paperRefId"),
    )
    protocol_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("protocol_id", "protocolId"),
    )
    run_count: int = Field(
        default=0,
        validation_alias=AliasChoices("run_count", "runCount"),
    )
    deleted_at: str | None = Field(
        default=None,
        validation_alias=AliasChoices("deleted_at", "deletedAt"),
    )
    updated_at: str | None = Field(
        default=None,
        validation_alias=AliasChoices("updated_at", "updatedAt"),
    )

    @field_validator("hypothesis", "conclusion_summary", "code", "domain", mode="before")
    @classmethod
    def _none_to_empty(cls, value: Any) -> str:
        return str(value) if value is not None else ""


class RunSummaryRecord(BaseModel):
    """Experiment trial/run summary with hyperparameters, summary metrics, and lifecycle flags."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str
    experiment_id: str = Field(
        default="",
        validation_alias=AliasChoices("experiment_id", "experimentId"),
    )
    sweep_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("sweep_id", "sweepId"),
    )
    name: str
    status: str = "running"
    seed: int | None = None
    device: str = ""
    tags: tuple[str, ...] = ()
    is_baseline: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_baseline", "isBaseline"),
    )
    is_sota: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_sota", "isSota"),
    )
    is_frozen: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_frozen", "isFrozen"),
    )
    frozen_at: str | None = Field(
        default=None,
        validation_alias=AliasChoices("frozen_at", "frozenAt"),
    )
    starred: bool = Field(
        default=False,
        validation_alias=AliasChoices("starred", "isStarred"),
    )
    stalled: bool = Field(
        default=False,
        validation_alias=AliasChoices("stalled", "isStalled"),
    )
    duration_ms: int | None = Field(
        default=None,
        validation_alias=AliasChoices("duration_ms", "durationMs"),
    )
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("hyperparameters", "hparams", "config"),
    )
    summary_metrics: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("summary_metrics", "summaryMetrics", "metrics"),
    )
    git_commit: str | None = Field(
        default=None,
        validation_alias=AliasChoices("git_commit", "gitCommit"),
    )
    deleted_at: str | None = Field(
        default=None,
        validation_alias=AliasChoices("deleted_at", "deletedAt"),
    )
    created_at: str | None = Field(
        default=None,
        validation_alias=AliasChoices("created_at", "createdAt"),
    )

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

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str
    kind: str = "output"
    name: str
    version: str = "v1"
    stage: str = "staging"
    format: str = ""
    size_bytes: int | None = Field(
        default=None,
        validation_alias=AliasChoices("size_bytes", "sizeBytes"),
    )
    sha256: str | None = None
    file_node_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("file_node_id", "fileNodeId"),
    )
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

    model_config = ConfigDict(frozen=True, extra="ignore")

    order: int = 1
    title: str
    instruction: str = ""
    verification: str | None = None
    completed: bool = False


class ProtocolRecord(BaseModel):
    """Experimental protocol specifying ordered steps, version, and optional DOI."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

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

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str
    experiment_id: str = Field(
        default="",
        validation_alias=AliasChoices("experiment_id", "experimentId"),
    )
    name: str
    method: str = "random"
    status: str = "active"
    objective_key: str = Field(
        default="loss",
        validation_alias=AliasChoices("objective_key", "objectiveKey"),
    )
    objective_direction: str = Field(
        default="minimize",
        validation_alias=AliasChoices("objective_direction", "objectiveDirection"),
    )
    max_trials: int | None = Field(
        default=None,
        validation_alias=AliasChoices("max_trials", "maxTrials"),
    )
    trial_count: int = Field(
        default=0,
        validation_alias=AliasChoices("trial_count", "trialCount"),
    )
    search_space: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("search_space", "searchSpace"),
    )

    @field_validator("search_space", mode="before")
    @classmethod
    def _clean_space(cls, value: Any) -> dict[str, Any]:
        return _coerce_dict(value)


class CapsuleRecord(BaseModel):
    """Reproducibility capsule capturing container/environment provenance and attestation state."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str
    run_id: str = Field(
        default="",
        validation_alias=AliasChoices("run_id", "runId"),
    )
    name: str
    docker_digest: str | None = Field(
        default=None,
        validation_alias=AliasChoices("docker_digest", "dockerDigest"),
    )
    base_image: str | None = Field(
        default=None,
        validation_alias=AliasChoices("base_image", "baseImage"),
    )
    python_version: str | None = Field(
        default=None,
        validation_alias=AliasChoices("python_version", "pythonVersion"),
    )
    cuda_version: str | None = Field(
        default=None,
        validation_alias=AliasChoices("cuda_version", "cudaVersion"),
    )
    repro_command: str | None = Field(
        default=None,
        validation_alias=AliasChoices("repro_command", "reproCommand"),
    )
    attested_at: str | None = Field(
        default=None,
        validation_alias=AliasChoices("attested_at", "attestedAt"),
    )
    attestation_status: str | None = Field(
        default=None,
        validation_alias=AliasChoices("attestation_status", "attestationStatus"),
    )


class WorkItemLinkRecord(BaseModel):
    """Cross-module link connecting an experiment or run to a project work item."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str = ""
    work_item_id: str = Field(
        validation_alias=AliasChoices("work_item_id", "workItemId"),
    )
    entity_id: str = Field(
        validation_alias=AliasChoices("entity_id", "entityId"),
    )
    experiment_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("experiment_id", "experimentId"),
    )
    run_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("run_id", "runId"),
    )
    title: str = ""


class ExperimentContextSnapshot(BaseModel):
    """Hydrated workspace snapshot injected into `experiment_agent` planner & synthesizer prompts."""

    model_config = ConfigDict(frozen=True)

    scope: ExperimentScope
    ui_context: ActiveExperimentsUIContext
    experiments: tuple[ExperimentSummary, ...] = ()
    active_experiment: ExperimentSummary | None = None
    runs: tuple[RunSummaryRecord, ...] = ()
    active_run: RunSummaryRecord | None = None
