"""Application facade for `project_agent` encapsulating workspace hydration and runtime wiring."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from ai.agents.project.adapters.gateway.contracts import (
    ProjectGateway,
    ProjectGatewayError,
    ProjectLabel,
    ProjectMember,
    ProjectSummary,
    WorkflowState,
)
from ai.agents.project.capabilities.resolution.context_builder import format_project_context
from ai.agents.project.capabilities.resolution.contracts import ProjectContextSnapshot
from ai.agents.project.capabilities.tools.contracts import ProjectToolRegistry, ProjectToolRuntime
from ai.agents.project.capabilities.tools.registry import build_default_project_tool_registry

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

    async def hydrate(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Hydrate active project metadata, workflow states, members, and labels into state updates."""
        raw_ctx = dict(state.get("raw_context") or {})
        space_id = str(state.get("space_id") or raw_ctx.get("space_id") or "").strip()
        user_id = str(state.get("user_id") or raw_ctx.get("user_id") or "").strip()
        raw_pid = state.get("project_id") or raw_ctx.get("project_id")
        project_id = str(raw_pid).strip() if isinstance(raw_pid, str) and raw_pid.strip() else None

        runtime = self.build_runtime(state)
        projects = runtime.projects
        if not projects:
            try:
                projects = await self.gateway.projects.list_projects()
            except (ProjectGatewayError, TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed to list projects: %s", exc)
                projects = []
            runtime.projects = projects

        if not project_id and len(projects) == 1:
            project_id = projects[0].id

        active_project: ProjectSummary | None = None
        states: list[WorkflowState] = []
        members: list[ProjectMember] = []
        labels: list[ProjectLabel] = []

        if project_id:
            active_project = next(
                (p for p in projects if p.id == project_id or p.identifier == project_id),
                None,
            )
            try:
                if active_project is None:
                    active_project = await self.gateway.projects.get_project(project_id)
                project_id = active_project.id or project_id
                states, members, labels = await asyncio.gather(
                    self.gateway.projects.list_workflow_states(project_id),
                    self.gateway.projects.list_members(project_id, limit=100),
                    self.gateway.projects.list_labels(project_id),
                )
            except (ProjectGatewayError, TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed for project %s: %s", project_id, exc)

        snapshot = ProjectContextSnapshot(
            active_project=active_project,
            projects=tuple(projects),
            workflow_states=tuple(states),
            members=tuple(members),
            labels=tuple(labels),
            user_id=user_id,
            space_id=space_id,
        )
        snapshot_text = format_project_context(snapshot)

        if project_id:
            if states:
                runtime.states_by_project[project_id] = states
            if members:
                runtime.members_by_project[project_id] = members
            if labels:
                runtime.labels_by_project[project_id] = labels

        cache_updates = runtime.to_state_updates()
        cache_updates.pop("widgets", None)
        return {
            "project_id": project_id,
            "context_snapshot_text": snapshot_text,
            **cache_updates,
        }


__all__ = ["ProjectApplication"]
