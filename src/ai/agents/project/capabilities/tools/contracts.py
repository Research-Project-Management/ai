"""Command, runtime cache, HITL confirmation, and tool registry contracts for `project_agent`."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ai.agent_runtime.workflow.registry import ToolRegistry
from ai.agents.project.adapters.gateway.contracts import (
    ProjectGateway,
    ProjectGatewayError,
    ProjectLabel,
    ProjectMember,
    ProjectScope,
    ProjectSummary,
    WorkflowState,
)
from ai.agents.project.domain.resolution.contracts import (
    CandidateItem,
    ResolutionResult,
)
from ai.agents.project.domain.resolution.resolver import (
    resolve_entity,
    resolve_label,
    resolve_member,
    resolve_project,
    resolve_workflow_state,
)
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.identity.space import resolve_agent_space

ProjectRiskTier = Literal["read", "write", "destructive"]
UndoPolicy = Literal["reversible", "irreversible", "conditional"]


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
    states_by_space: dict[str, list[WorkflowState]] = field(default_factory=dict)
    members_by_space: dict[str, list[ProjectMember]] = field(default_factory=dict)
    labels_by_space: dict[str, list[ProjectLabel]] = field(default_factory=dict)
    widgets: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""

    async def get_projects(self) -> list[ProjectSummary]:
        if not self.projects:
            self.projects = await self.gateway.projects.list_projects()
        return self.projects

    async def named_project_space(self) -> tuple[str | None, str | None]:
        """Resolve an unambiguous Project named in the current user turn."""
        if not self.scope.is_personal_space or not self.query.strip():
            return None, None
        projects = await self.get_projects()
        matches = [
            project
            for project in projects
            if project.name.strip()
            and re.search(
                rf"(?<!\w){re.escape(project.name.strip())}(?!\w)",
                self.query,
                re.IGNORECASE,
            )
        ]
        if len(matches) > 1:
            return None, "Multiple Projects were named; specify one Project."
        if not matches:
            return None, None
        if not matches[0].space_id.strip():
            return None, f"Project '{matches[0].name}' has no canonical space_id mapping."
        return matches[0].space_id.strip(), None

    async def resolve_space_id(self, explicit: str | None = None) -> tuple[str | None, str | None]:
        """Resolve a user reference to the canonical Space ID, never a Project ID."""
        raw = (explicit or "").strip()
        if raw:
            if self.scope.space_id and raw == self.scope.space_id.strip():
                return self.scope.space_id.strip(), None
            projects = await self.get_projects()
            if any(p.space_id.strip() == raw for p in projects):
                return raw, None
            res = resolve_project(raw, projects)
            if res.ok and res.match is not None:
                matched = next((p for p in projects if p.id == res.match.id), None)
                if matched is not None and matched.space_id.strip():
                    return matched.space_id.strip(), None
                return None, (
                    f"Project '{raw}' has no canonical space_id mapping. "
                    "The Project ID cannot be used as a Space ID."
                )
            if res.ambiguous:
                return None, res.error
            try:
                fetched = await self.gateway.projects.get_project(raw)
                if fetched.id and all(p.id != fetched.id for p in self.projects):
                    self.projects.append(fetched)
                if fetched.space_id.strip():
                    return fetched.space_id.strip(), None
                return None, (
                    f"Project '{raw}' has no canonical space_id mapping. "
                    "The Project ID cannot be used as a Space ID."
                )
            except ProjectGatewayError:
                # Direct backend lookup failed; surface the entity-resolver diagnostic.
                return None, res.error or f"Project '{raw}' was not found."

        named_space, named_error = await self.named_project_space()
        if named_space or named_error:
            return named_space, named_error
        if self.scope.space_id and self.scope.space_id.strip():
            return self.scope.space_id.strip(), None

        return None, "No active project Space is selected. Specify `space_id` or project name."

    async def resolve_project_id(self, space_id: str) -> tuple[str | None, str | None]:
        """Resolve a canonical Space scope to the Project CRUD identifier."""
        clean_space = space_id.strip()
        if not clean_space:
            return None, "A canonical space_id is required to resolve a project_id."
        if self.scope.is_personal_space and clean_space == self.scope.space_id.strip():
            return None, f"Space '{clean_space}' is a personal space and has no associated project."
        projects = await self.get_projects()
        project = next((p for p in projects if p.space_id.strip() == clean_space), None)
        if project is None:
            project_id_match = next((p for p in projects if p.id.strip() == clean_space), None)
            if project_id_match is not None:
                return None, (
                    f"'{clean_space}' is a project_id, not a space_id. "
                    "Use the project's canonical space_id."
                )
            return None, f"No project is associated with Space '{clean_space}'."
        if not project.id.strip():
            return None, f"Space '{clean_space}' maps to a project without a project_id."
        return project.id.strip(), None

    async def get_states(self, space_id: str) -> list[WorkflowState]:
        if space_id not in self.states_by_space:
            self.states_by_space[space_id] = await self.gateway.projects.list_workflow_states(
                space_id
            )
        return self.states_by_space[space_id]

    async def get_members(self, space_id: str) -> list[ProjectMember]:
        clean_space = space_id.strip()
        if clean_space not in self.members_by_space:
            self.members_by_space[clean_space] = await self.gateway.projects.list_members(
                clean_space, limit=100
            )
        return self.members_by_space[clean_space]

    async def get_labels(self, space_id: str) -> list[ProjectLabel]:
        if space_id not in self.labels_by_space:
            self.labels_by_space[space_id] = await self.gateway.projects.list_labels(space_id)
        return self.labels_by_space[space_id]

    @classmethod
    def from_state(cls, state: Mapping[str, Any], gateway: ProjectGateway) -> ProjectToolRuntime:
        """Hydrate a turn-scoped runtime from LangGraph state caches."""
        raw_context = state.get("raw_context")
        raw_ctx: Mapping[str, Any] = raw_context if isinstance(raw_context, Mapping) else {}
        verified = resolve_agent_space(state, raw_ctx)
        scope = ProjectScope(
            space_id=verified.space_id,
            space_type=verified.space_type,
            user_id=str(state.get("user_id") or raw_ctx.get("user_id") or ""),
        )
        return cls(
            gateway=gateway,
            scope=scope,
            projects=_restore_models(state.get("projects_cache"), ProjectSummary),
            states_by_space=_restore_model_map(state.get("states_cache"), WorkflowState),
            members_by_space=_restore_model_map(state.get("members_cache"), ProjectMember),
            labels_by_space=_restore_model_map(state.get("labels_cache"), ProjectLabel),
            widgets=list(state.get("widgets") or ()),
            query=str(state.get("query") or ""),
        )

    def to_state_updates(self) -> dict[str, Any]:
        """Serialize mutable entity caches and UI widgets back into LangGraph state."""
        return {
            "projects_cache": [p.model_dump(mode="json") for p in self.projects],
            "states_cache": {
                k: [s.model_dump(mode="json") for s in v] for k, v in self.states_by_space.items()
            },
            "members_cache": {
                k: [m.model_dump(mode="json") for m in v] for k, v in self.members_by_space.items()
            },
            "labels_cache": {
                k: [lb.model_dump(mode="json") for lb in v] for k, v in self.labels_by_space.items()
            },
            "widgets": self.widgets,
        }

    async def resolve_state(self, space_id: str, state: str) -> ResolutionResult:
        return resolve_workflow_state(state, await self.get_states(space_id))

    async def resolve_member(self, space_id: str, member: str) -> ResolutionResult:
        return resolve_member(member, await self.get_members(space_id))

    async def resolve_label(self, space_id: str, label: str) -> ResolutionResult:
        return resolve_label(label, await self.get_labels(space_id))

    async def resolve_state_id(self, space_id: str, state: str) -> tuple[str | None, str | None]:
        res = await self.resolve_state(space_id, state)
        if not res.ok or res.match is None:
            return None, res.error
        return res.match.id, None

    async def resolve_member_id(self, space_id: str, member: str) -> tuple[str | None, str | None]:
        res = await self.resolve_member(space_id, member)
        if not res.ok or res.match is None:
            return None, res.error
        return res.match.id, None

    async def resolve_label_ids(
        self, space_id: str, labels: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        proj_labels = await self.get_labels(space_id)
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

    async def fetch_milestones_safe(self, space_id: str) -> list[dict[str, Any]]:
        """Fetch optional project milestones with fail-open error handling."""
        try:
            return await self.gateway.planning.list_milestones(space_id)
        except (ProjectGatewayError, OSError, TimeoutError):
            # Fail-open when milestone endpoint is transiently unavailable.
            return []

    async def fetch_cpm_safe(self, space_id: str) -> dict[str, Any]:
        """Fetch optional project CPM analysis with fail-open error handling."""
        try:
            return await self.gateway.analytics.get_project_cpm(space_id)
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
    undo_policy: UndoPolicy | None = None
    idempotent: bool
    handler: Callable[..., Awaitable[ProjectToolResult]]
    describe_confirmation: Callable[[dict[str, Any]], str] | None = None

    @field_validator("handler")
    @classmethod
    def _require_async_handler(
        cls, handler: Callable[..., Awaitable[ProjectToolResult]]
    ) -> Callable[..., Awaitable[ProjectToolResult]]:
        if not inspect.iscoroutinefunction(handler):
            raise ValueError("Project tool handler must be async")
        return handler

    @model_validator(mode="after")
    def _require_undo_policy_for_writes(self) -> Self:
        if self.risk_tier != "read" and self.undo_policy is None:
            raise ValueError(f"Write tool '{self.name}' must declare undo_policy")
        if self.risk_tier == "read" and self.undo_policy is not None:
            raise ValueError(f"Read tool '{self.name}' cannot declare undo_policy")
        return self

    def format_confirmation(self, validated_args: dict[str, Any]) -> str:
        """Build human-readable confirmation text for this tool."""
        if self.describe_confirmation is not None:
            return self.describe_confirmation(validated_args)
        return f"Confirm executing project action `{self.name}`"


class ProjectToolRegistry(ToolRegistry[ProjectToolSpec]):
    """Registry of project tools used for planner formatting and policy gates."""

    label = "project"
