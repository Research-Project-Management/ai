"""Application facade for `project_agent` encapsulating space hydration and runtime wiring."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any, Literal, cast

from ai.agents.project.adapters.gateway.contracts import (
    ProjectGateway,
    ProjectGatewayError,
    ProjectLabel,
    ProjectMember,
    ProjectSummary,
    WorkflowState,
)
from ai.agents.project.capabilities.tools.contracts import (
    ProjectToolRegistry,
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.agents.project.capabilities.tools.registry import (
    build_default_project_tool_registry,
)
from ai.agents.project.domain.resolution.context_builder import format_project_context
from ai.agents.project.domain.resolution.contracts import ProjectContextSnapshot
from ai.shared.contracts.identity.space import read_space_identity

logger = logging.getLogger(__name__)


class ProjectApplication:
    """Ring-1 application boundary mediating between `project.workflow` and `project.gateway`."""

    gateway_error: type[Exception] = ProjectGatewayError

    def __init__(
        self,
        *,
        gateway: ProjectGateway,
        tool_registry: ProjectToolRegistry | None = None,
    ) -> None:
        self.gateway = gateway
        self.tool_registry: ProjectToolRegistry = (
            tool_registry or build_default_project_tool_registry()
        )

    def build_runtime(self, state: Mapping[str, Any]) -> ProjectToolRuntime:
        """Reconstruct a mutable `ProjectToolRuntime` from workflow state caches."""
        return ProjectToolRuntime.from_state(state, self.gateway)

    async def execute_tool(
        self, runtime: ProjectToolRuntime, spec: ProjectToolSpec, arguments: Any
    ) -> ProjectToolResult:
        """Execute one approved capability through the application boundary."""
        return await spec.handler(runtime, arguments)

    async def hydrate(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Hydrate active project metadata, workflow states, members, and labels into state updates."""
        raw_ctx = dict(state.get("raw_context") or {})
        identity = read_space_identity(state) or read_space_identity(raw_ctx)
        space_id = identity.space_id if identity is not None else ""
        space_type = cast(
            Literal["personal", "project"], identity.space_type if identity is not None else ""
        )
        user_id = str(state.get("user_id") or raw_ctx.get("user_id") or "").strip()

        runtime = self.build_runtime(state)
        if space_type not in {"personal", "project"}:
            raise ValueError("project_agent requires a verified space_type")
        if not space_id:
            raise ValueError("project_agent requires a canonical space_id")

        projects = runtime.projects
        if not projects:
            try:
                projects = await self.gateway.projects.list_projects()
            except ProjectGatewayError:
                # Authentication/authorization and backend contract failures are
                # not equivalent to an empty project list. Preserve the gateway
                # error so the caller can return an accurate backend failure.
                raise
            except (TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed to list projects: %s", exc)
                projects = []
            runtime.projects = projects

        active_project: ProjectSummary | None = None
        states: list[WorkflowState] = []
        members: list[ProjectMember] = []
        labels: list[ProjectLabel] = []

        if space_type == "project":
            active_project = next(
                (p for p in projects if p.space_id == space_id),
                None,
            )
            if active_project is None:
                raise ValueError(f"No project is associated with canonical Space '{space_id}'")
            try:
                states, members, labels = await asyncio.gather(
                    self.gateway.projects.list_workflow_states(space_id),
                    self.gateway.projects.list_members(space_id, limit=100),
                    self.gateway.projects.list_labels(space_id),
                )
            except (ProjectGatewayError, TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed for project %s: %s", space_id, exc)

        snapshot = ProjectContextSnapshot(
            active_project=active_project,
            projects=tuple(projects),
            workflow_states=tuple(states),
            members=tuple(members),
            labels=tuple(labels),
            user_id=user_id,
            space_id=space_id or "",
            space_type=space_type,
        )
        snapshot_text = format_project_context(snapshot)

        if space_id:
            if states:
                runtime.states_by_space[space_id] = states
            if members:
                runtime.members_by_space[space_id] = members
            if labels:
                runtime.labels_by_space[space_id] = labels

        cache_updates = runtime.to_state_updates()
        cache_updates.pop("widgets", None)
        return {
            "space_id": space_id,
            "space_type": space_type,
            "context_snapshot_text": snapshot_text,
            **cache_updates,
        }


__all__ = ["ProjectApplication"]
