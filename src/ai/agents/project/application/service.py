"""Application facade for `project_agent` encapsulating space hydration and runtime wiring."""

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
        space_id = str(state.get("space_id") or raw_ctx.get("space_id") or "").strip()
        space_type = str(state.get("space_type") or raw_ctx.get("space_type") or "").strip().lower()
        user_id = str(state.get("user_id") or raw_ctx.get("user_id") or "").strip()

        runtime = self.build_runtime(state)
        space_id = space_id or None

        projects = runtime.projects
        if not projects:
            try:
                projects = await self.gateway.projects.list_projects()
            except (ProjectGatewayError, TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed to list projects: %s", exc)
                projects = []
            runtime.projects = projects

        if space_id and not projects:
            logger.warning(
                "project_agent cannot verify Space '%s' without project mapping; failing closed",
                space_id,
            )
            space_id = None

        if space_id:
            legacy_project = next((p for p in projects if p.id == space_id), None)
            if legacy_project is not None:
                if legacy_project.space_id.strip():
                    space_id = legacy_project.space_id.strip()
                else:
                    logger.warning(
                        "project_agent project %s has no canonical space_id mapping",
                        space_id,
                    )
                    space_id = None

        active_project: ProjectSummary | None = None
        states: list[WorkflowState] = []
        members: list[ProjectMember] = []
        labels: list[ProjectLabel] = []

        if space_id and space_type != "personal":
            active_project = next(
                (p for p in projects if p.space_id == space_id),
                None,
            )
            try:
                if active_project is None:
                    logger.warning(
                        "project_agent hydration: no project is associated with Space '%s'",
                        space_id,
                    )
                else:
                    space_id = active_project.space_id or space_id
                    states, members, labels = await asyncio.gather(
                        self.gateway.projects.list_workflow_states(space_id),
                        self.gateway.projects.list_members(active_project.id, limit=100),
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
            "context_snapshot_text": snapshot_text,
            **cache_updates,
        }


__all__ = ["ProjectApplication"]
