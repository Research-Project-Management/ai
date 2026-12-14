"""Command, runtime cache, HITL confirmation, and tool registry contracts for `project_agent`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.agents.project.adapters.gateway.contracts import (
    ProjectGateway,
    ProjectGatewayError,
    ProjectLabel,
    ProjectMember,
    ProjectScope,
    ProjectSummary,
    WorkflowState,
)
from ai.agents.project.capabilities.resolution.contracts import CandidateItem, ResolutionResult
from ai.agents.project.capabilities.resolution.resolver import (
    resolve_entity,
    resolve_label,
    resolve_member,
    resolve_project,
    resolve_workflow_state,
)
from ai.shared.contracts.citation import CitationItem
from ai.shared.workflow.registry import ToolRegistry

ProjectRiskTier = Literal["read", "write", "destructive"]


def _restore_models[T: BaseModel](raw_list: Any, cls: type[T]) -> list[T]:
    if not isinstance(raw_list, list):
        return []
    return [cls.model_validate(item) for item in raw_list if isinstance(item, dict)]


def _restore_model_map[T: BaseModel](raw_map: Any, cls: type[T]) -> dict[str, list[T]]:
    if not isinstance(raw_map, dict):
        return {}
    return {str(k): _restore_models(v, cls) for k, v in raw_map.items() if isinstance(v, list)}


@dataclass
class ProjectToolRuntime:
    """Mutable per-turn execution runtime holding turn-scoped entity caches and UI widgets."""

    gateway: ProjectGateway
    scope: ProjectScope
    projects: list[ProjectSummary] = field(default_factory=list)
    states_by_project: dict[str, list[WorkflowState]] = field(default_factory=dict)
    members_by_project: dict[str, list[ProjectMember]] = field(default_factory=dict)
    labels_by_project: dict[str, list[ProjectLabel]] = field(default_factory=dict)
    widgets: list[dict[str, Any]] = field(default_factory=list)

    async def get_projects(self) -> list[ProjectSummary]:
        if not self.projects:
            self.projects = await self.gateway.projects.list_projects()
        return self.projects

    async def resolve_project_id(
        self, explicit: str | None = None
    ) -> tuple[str | None, str | None]:
        raw = (explicit or "").strip()
        if raw:
            if self.scope.project_id and raw == self.scope.project_id.strip():
                return self.scope.project_id.strip(), None
            projects = await self.get_projects()
            res = resolve_project(raw, projects)
            if res.ok and res.match is not None:
                return res.match.id, None
            if res.ambiguous:
                return None, res.error
            try:
                fetched = await self.gateway.projects.get_project(raw)
                if fetched.id and all(p.id != fetched.id for p in self.projects):
                    self.projects.append(fetched)
                return fetched.id, None
            except ProjectGatewayError:
                # Direct backend lookup failed; surface the entity-resolver diagnostic.
                return None, res.error or f"Project '{raw}' was not found."

        if self.scope.project_id and self.scope.project_id.strip():
            return self.scope.project_id.strip(), None

        projects = await self.get_projects()
        if len(projects) == 1:
            return projects[0].id, None
        if not projects:
            return None, "No accessible projects found for the current user."
        choices = ", ".join(f"'{p.name}'" for p in projects[:8])
        return None, (
            f"Multiple projects available ({choices}). Specify `project_id` or project name."
        )

    async def get_states(self, project_id: str) -> list[WorkflowState]:
        if project_id not in self.states_by_project:
            self.states_by_project[project_id] = await self.gateway.projects.list_workflow_states(
                project_id
            )
        return self.states_by_project[project_id]

    async def get_members(self, project_id: str) -> list[ProjectMember]:
        if project_id not in self.members_by_project:
            self.members_by_project[project_id] = await self.gateway.projects.list_members(
                project_id, limit=100
            )
        return self.members_by_project[project_id]

    async def get_labels(self, project_id: str) -> list[ProjectLabel]:
        if project_id not in self.labels_by_project:
            self.labels_by_project[project_id] = await self.gateway.projects.list_labels(project_id)
        return self.labels_by_project[project_id]

    @classmethod
    def from_state(cls, state: Mapping[str, Any], gateway: ProjectGateway) -> ProjectToolRuntime:
        """Hydrate a turn-scoped runtime from LangGraph state caches."""
        scope = ProjectScope(
            space_id=str(state.get("space_id") or ""),
            project_id=state.get("project_id"),
            user_id=str(state.get("user_id") or ""),
        )
        return cls(
            gateway=gateway,
            scope=scope,
            projects=_restore_models(state.get("projects_cache"), ProjectSummary),
            states_by_project=_restore_model_map(state.get("states_cache"), WorkflowState),
            members_by_project=_restore_model_map(state.get("members_cache"), ProjectMember),
            labels_by_project=_restore_model_map(state.get("labels_cache"), ProjectLabel),
            widgets=list(state.get("widgets") or ()),
        )

    def to_state_updates(self) -> dict[str, Any]:
        """Serialize mutable entity caches and UI widgets back into LangGraph state."""
        return {
            "projects_cache": [p.model_dump(mode="json") for p in self.projects],
            "states_cache": {
                k: [s.model_dump(mode="json") for s in v] for k, v in self.states_by_project.items()
            },
            "members_cache": {
                k: [m.model_dump(mode="json") for m in v]
                for k, v in self.members_by_project.items()
            },
            "labels_cache": {
                k: [lb.model_dump(mode="json") for lb in v]
                for k, v in self.labels_by_project.items()
            },
            "widgets": self.widgets,
        }

    async def resolve_state(self, project_id: str, state: str) -> ResolutionResult:
        return resolve_workflow_state(state, await self.get_states(project_id))

    async def resolve_member(self, project_id: str, member: str) -> ResolutionResult:
        return resolve_member(member, await self.get_members(project_id))

    async def resolve_label(self, project_id: str, label: str) -> ResolutionResult:
        return resolve_label(label, await self.get_labels(project_id))

    async def resolve_state_id(self, project_id: str, state: str) -> tuple[str | None, str | None]:
        res = await self.resolve_state(project_id, state)
        if not res.ok or res.match is None:
            return None, res.error
        return res.match.id, None

    async def resolve_member_id(
        self, project_id: str, member: str
    ) -> tuple[str | None, str | None]:
        res = await self.resolve_member(project_id, member)
        if not res.ok or res.match is None:
            return None, res.error
        return res.match.id, None

    async def resolve_label_ids(
        self, project_id: str, labels: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        proj_labels = await self.get_labels(project_id)
        candidates = [CandidateItem(id=lb.id, name=lb.name) for lb in proj_labels]
        exact_id_index: dict[str, str | None] = {}
        exact_name_index: dict[str, str | None] = {}
        for lb in proj_labels:
            id_key = lb.id.strip().lower()
            if id_key:
                exact_id_index[id_key] = None if id_key in exact_id_index else lb.id
            name_key = lb.name.strip().lower()
            if name_key:
                exact_name_index[name_key] = None if name_key in exact_name_index else lb.id

        resolved_ids: list[str] = []
        unresolved_names: list[str] = []
        for raw_lb in labels:
            key = raw_lb.strip().lower()
            fast_id = exact_id_index.get(key) or exact_name_index.get(key)
            if fast_id is not None:
                resolved_ids.append(fast_id)
                continue
            res = resolve_entity(raw_lb, candidates, entity_type="label")
            if res.ok and res.match is not None:
                resolved_ids.append(res.match.id)
            else:
                unresolved_names.append(raw_lb)
        return resolved_ids, unresolved_names

    async def fetch_milestones_safe(self, project_id: str) -> list[dict[str, Any]]:
        """Fetch optional project milestones with fail-open error handling."""
        try:
            return await self.gateway.planning.list_milestones(project_id)
        except (ProjectGatewayError, OSError, TimeoutError):
            # Fail-open when milestone endpoint is transiently unavailable.
            return []

    async def fetch_cpm_safe(self, project_id: str) -> dict[str, Any]:
        """Fetch optional project CPM analysis with fail-open error handling."""
        try:
            return await self.gateway.analytics.get_project_cpm(project_id)
        except (ProjectGatewayError, OSError, TimeoutError):
            # Fail-open when CPM endpoint is transiently unavailable.
            return {}

    def add_widget(self, widget: dict[str, Any]) -> None:
        w_key = (widget.get("type"), widget.get("title"))
        for idx, existing in enumerate(self.widgets):
            if (existing.get("type"), existing.get("title")) == w_key:
                self.widgets[idx] = widget
                return
        self.widgets.append(widget)


class ProjectToolResult(BaseModel):
    """Normalized execution output returned by every Project tool."""

    model_config = ConfigDict(frozen=True)

    tool: str
    status: Literal["ok", "error", "rejected"] = "ok"
    data: Any = None
    error: str | None = None
    citations: tuple[CitationItem, ...] = ()


class ProjectToolSpec(BaseModel):
    """Command specification pairing schema, risk tier, handler, and confirmation formatter."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    args_schema: type[BaseModel]
    risk_tier: ProjectRiskTier
    idempotent: bool
    handler: Any
    describe_confirmation: Callable[[dict[str, Any]], str] | None = None

    def format_confirmation(self, validated_args: dict[str, Any]) -> str:
        """Build human-readable confirmation text for this tool."""
        if self.describe_confirmation is not None:
            return self.describe_confirmation(validated_args)
        return f"Confirm executing project action `{self.name}`"


class ProjectToolRegistry(ToolRegistry[ProjectToolSpec]):
    """Registry of project tools used for planner formatting and policy gates."""

    label = "project"
