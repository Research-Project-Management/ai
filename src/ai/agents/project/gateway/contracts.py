"""Gateway protocols and normalized DTOs for `project_agent`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.gateway.transport import BackendGatewayError


class ProjectGatewayError(BackendGatewayError):
    """Normalized HTTP/connection error raised by `ProjectGateway` adapters."""


class ProjectScope(BaseModel):
    """Per-request user & project/space context propagated to gateway calls."""

    model_config = ConfigDict(frozen=True)

    space_id: str = ""
    project_id: str | None = None
    user_id: str = ""


class ProjectSummary(BaseModel):
    """Normalized Flux project record."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    identifier: str = ""
    description: str = ""
    priority: str = "none"
    state_name: str = ""
    state_id: str | None = None
    start_date: str | None = None
    target_date: str | None = None
    is_archived: bool = False
    your_role: str = ""
    member_count: int = 0


class ProjectOverview(BaseModel):
    """Comprehensive project overview dashboard snapshot."""

    model_config = ConfigDict(frozen=True)

    project_id: str
    name: str
    identifier: str = ""
    description: str = ""
    priority: str = "none"
    state_name: str = ""
    total_members: int = 0
    lead_name: str = ""
    total_work_items: int = 0
    completed: int = 0
    started: int = 0
    unstarted: int = 0
    backlog: int = 0
    cancelled: int = 0
    overdue: int = 0
    completion_percentage: float = 0.0
    pages_count: int = 0
    library_count: int = 0
    current_update_status: str | None = None
    current_update_message: str | None = None
    recent_activities: list[dict[str, Any]] = Field(default_factory=list)


class ProjectMember(BaseModel):
    """Normalized project member with role and user identity."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    name: str
    email: str = ""
    avatar: str | None = None
    role: str = "contributor"


class WorkflowState(BaseModel):
    """Kanban workflow column/state belonging to work items in a project."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    group: str = "unstarted"
    color: str = ""
    sequence: int = 0
    is_default: bool = False


class ProjectLabel(BaseModel):
    """Work-item label defined in a project."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    color: str = ""
    description: str = ""
    type: str = "work_item"
    parent_id: str | None = None


class WorkItemSummary(BaseModel):
    """Normalized work item record used across tools, analytics, and widgets."""

    model_config = ConfigDict(frozen=True)

    id: str
    identifier: str = ""
    title: str
    description: str = ""
    project_id: str = ""
    project_name: str = ""
    column_id: str | None = None
    state_name: str = ""
    state_group: str = ""
    priority: str = "none"
    completed: bool = False
    is_archived: bool = False
    assignee_id: str | None = None
    assignee_name: str = ""
    assignee_ids: tuple[str, ...] = ()
    assignee_names: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    label_ids: tuple[str, ...] = ()
    start_date: str | None = None
    due_date: str | None = None
    is_overdue: bool = False
    parent_work_item_id: str | None = None
    child_count: int = 0
    created_at: str | None = None
    updated_at: str | None = None


class WorkItemComment(BaseModel):
    """Normalized work-item discussion comment."""

    model_config = ConfigDict(frozen=True)

    id: str
    work_item_id: str = ""
    author_id: str = ""
    author_name: str = ""
    content: str
    created_at: str | None = None


class ProjectAnalytics(BaseModel):
    """Project-level dimensional KPIs, state counts, and assignee workload."""

    model_config = ConfigDict(frozen=True)

    project_id: str = ""
    total_items: int = 0
    completed_items: int = 0
    in_progress_items: int = 0
    overdue_items: int = 0
    unassigned_items: int = 0
    completion_rate: float = 0.0
    state_groups: dict[str, int] = Field(default_factory=dict)
    states: list[dict[str, Any]] = Field(default_factory=list)
    priority: dict[str, int] = Field(default_factory=dict)
    assignee: list[dict[str, Any]] = Field(default_factory=list)
    labels: list[dict[str, Any]] = Field(default_factory=list)


class ActivityEntry(BaseModel):
    """Project or workspace activity feed item."""

    model_config = ConfigDict(frozen=True)

    id: str
    entity_type: str = ""
    entity_id: str = ""
    verb: str = ""
    field: str | None = None
    old_value: str | None = None
    new_value: str | None = None
    actor_name: str = ""
    project_name: str = ""
    created_at: str | None = None


class ProjectsPort(Protocol):
    """Projects, members, workflow states, labels, and activity feed."""

    async def list_projects(
        self,
        *,
        project_type: Literal["created", "shared", "all"] = "all",
        search: str = "",
        priority: str | None = None,
        is_archived: bool | None = None,
    ) -> list[ProjectSummary]: ...
    async def get_project(self, project_id: str) -> ProjectSummary: ...
    async def get_project_overview(self, project_id: str) -> ProjectOverview: ...
    async def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        priority: str | None = None,
        start_date: str | None = None,
        target_date: str | None = None,
        is_archived: bool | None = None,
    ) -> ProjectSummary: ...
    async def list_members(
        self, project_id: str, *, role: str | None = None, search: str = "", limit: int = 50
    ) -> list[ProjectMember]: ...
    async def add_member(
        self, project_id: str, *, user_id: str, role: str = "contributor"
    ) -> ProjectMember: ...
    async def update_member_role(
        self, project_id: str, user_id: str, *, role: str
    ) -> ProjectMember: ...
    async def remove_member(self, project_id: str, user_id: str) -> dict[str, Any]: ...
    async def list_workflow_states(self, project_id: str) -> list[WorkflowState]: ...
    async def list_labels(self, project_id: str) -> list[ProjectLabel]: ...
    async def create_label(
        self, project_id: str, *, name: str, color: str | None = None, description: str | None = None
    ) -> ProjectLabel: ...
    async def delete_label(self, project_id: str, label_id: str) -> dict[str, Any]: ...
    async def list_activity(
        self,
        *,
        project_id: str | None = None,
        actor_id: str | None = None,
        entity_type: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        limit: int = 30,
    ) -> tuple[list[ActivityEntry], int]: ...


class WorkItemsPort(Protocol):
    """Work items (Kanban cards) and their comments."""

    async def list_work_items(
        self,
        project_id: str,
        *,
        column_id: str | None = None,
        state_group: str | None = None,
        priority: str | None = None,
        assignee_id: str | None = None,
        label: str | None = None,
        completed: bool | None = None,
        due_date: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        milestone_id: str | None = None,
        search: str = "",
        limit: int = 50,
    ) -> tuple[list[WorkItemSummary], int]: ...
    async def get_my_work_items(
        self,
        *,
        project_id: str | None = None,
        relation: Literal["assigned", "created", "subscribed", "all"] = "assigned",
    ) -> list[WorkItemSummary]: ...
    async def get_work_item(self, work_item_id: str) -> WorkItemSummary: ...
    async def create_work_item(
        self,
        project_id: str,
        *,
        title: str,
        description: str | None = None,
        column_id: str | None = None,
        assignee_id: str | None = None,
        priority: str | None = None,
        due_date: str | None = None,
        start_date: str | None = None,
        label_ids: Sequence[str] = (),
        labels: Sequence[str] = (),
        parent_work_item_id: str | None = None,
    ) -> WorkItemSummary: ...
    async def update_work_item(
        self,
        work_item_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        column_id: str | None = None,
        assignee_id: str | None = None,
        clear_assignee: bool = False,
        priority: str | None = None,
        due_date: str | None = None,
        start_date: str | None = None,
        completed: bool | None = None,
        label_ids: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
    ) -> WorkItemSummary: ...
    async def delete_work_item(self, work_item_id: str) -> dict[str, Any]: ...
    async def archive_work_item(
        self, work_item_id: str, *, project_id: str | None = None
    ) -> WorkItemSummary: ...
    async def assign_work_item(
        self, project_id: str, work_item_id: str, *, assignee_id: str | None = None
    ) -> dict[str, Any]: ...
    async def list_comments(self, work_item_id: str) -> list[WorkItemComment]: ...
    async def add_comment(
        self, work_item_id: str, *, content: str, project_id: str | None = None
    ) -> WorkItemComment: ...


class AnalyticsPort(Protocol):
    """Project KPIs, CPM schedule analysis, CRediT breakdown, and weekly reports."""

    async def get_project_analytics(self, project_id: str) -> ProjectAnalytics: ...
    async def get_project_cpm(self, project_id: str) -> dict[str, Any]: ...
    async def get_contribution_breakdown(
        self, project_id: str, *, milestone_id: str | None = None
    ) -> dict[str, Any]: ...
    async def get_weekly_report(self, project_id: str, *, days: int = 7) -> dict[str, Any]: ...


class PlanningPort(Protocol):
    """Milestones, status updates, work-item relations, project states, and item history."""

    async def list_milestones(
        self, project_id: str, *, status: str | None = None
    ) -> list[dict[str, Any]]: ...
    async def create_milestone(
        self,
        project_id: str,
        *,
        name: str,
        description: str | None = None,
        target_date: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]: ...
    async def update_milestone(
        self,
        project_id: str,
        milestone_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        target_date: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]: ...
    async def link_milestone_work_items(
        self, project_id: str, milestone_id: str, *, work_item_ids: Sequence[str]
    ) -> dict[str, Any]: ...
    async def list_status_updates(self, project_id: str) -> list[dict[str, Any]]: ...
    async def create_status_update(
        self, project_id: str, *, status: Literal["on_track", "at_risk", "off_track"], message: str
    ) -> dict[str, Any]: ...
    async def list_work_item_relations(self, work_item_id: str) -> list[dict[str, Any]]: ...
    async def add_work_item_relation(
        self, work_item_id: str, *, target_work_item_id: str, relation_type: str
    ) -> dict[str, Any]: ...
    async def remove_work_item_relation(
        self, work_item_id: str, target_work_item_id: str
    ) -> dict[str, Any]: ...
    async def list_project_states(self, project_id: str) -> list[dict[str, Any]]: ...
    async def get_work_item_history(
        self, work_item_id: str, *, sort: Literal["asc", "desc"] = "desc"
    ) -> list[dict[str, Any]]: ...


class ExperimentsPort(Protocol):
    """Experiments, runs, Welford/Ablation/Pareto comparison, and sweep analysis."""

    async def list_experiments(
        self, project_id: str, *, include_deleted: bool = False
    ) -> list[dict[str, Any]]: ...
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
    ) -> tuple[list[dict[str, Any]], int]: ...
    async def compare_experiment_runs(
        self,
        project_id: str,
        *,
        run_ids: Sequence[str],
        metric_directions: Mapping[str, Literal["minimize", "maximize"]] | None = None,
        objective_keys: Sequence[str] | None = None,
    ) -> dict[str, Any]: ...
    async def analyze_sweep(self, project_id: str, sweep_id: str) -> dict[str, Any]: ...
    async def list_experiment_artifacts(
        self,
        project_id: str,
        *,
        kind: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]: ...
    async def list_manuscript_syncs(
        self,
        project_id: str,
        *,
        page_id: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]: ...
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
    ) -> dict[str, Any]: ...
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
    ) -> dict[str, Any]: ...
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
    ) -> dict[str, Any]: ...


class ProjectGateway(Protocol):
    """Gateway protocol between `project_agent` and Flux Project Backend APIs."""

    @property
    def projects(self) -> ProjectsPort: ...
    @property
    def work_items(self) -> WorkItemsPort: ...
    @property
    def analytics(self) -> AnalyticsPort: ...
    @property
    def planning(self) -> PlanningPort: ...
    @property
    def experiments(self) -> ExperimentsPort: ...
