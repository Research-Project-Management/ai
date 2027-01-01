"""Contract tests for canonical Space ID ownership at the project gateway seam."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ai.agents.project.adapters.gateway.contracts import (
    ProjectMember,
    ProjectScope,
    ProjectSummary,
)
from ai.agents.project.capabilities.tools.contracts import ProjectToolRuntime
from ai.api.kernel.lifecycle.preparation import build_chat_graph_input
from ai.api.kernel.schemas import ChatRequest
from ai.shared.contracts.identity.space import SpaceContext


class _Projects:
    def __init__(self, rows: list[ProjectSummary]) -> None:
        self.rows = rows
        self.member_args: list[str] = []

    async def list_projects(self, **_kwargs: Any) -> list[ProjectSummary]:
        return list(self.rows)

    async def get_project(self, project_id: str) -> ProjectSummary:
        for row in self.rows:
            if row.id == project_id:
                return row
        raise RuntimeError("missing project")

    async def list_members(
        self, project_id: str, *, limit: int = 50, **_kwargs: Any
    ) -> list[ProjectMember]:
        del limit
        self.member_args.append(project_id)
        return [ProjectMember(user_id="u1", name="User One")]


def _runtime(rows: list[ProjectSummary]) -> tuple[ProjectToolRuntime, _Projects]:
    projects = _Projects(rows)
    gateway = SimpleNamespace(projects=projects)
    return (
        ProjectToolRuntime(
            gateway=gateway, scope=ProjectScope(space_id="space-1", space_type="project")
        ),
        projects,
    )


@pytest.mark.asyncio
async def test_project_name_or_id_resolves_to_canonical_space_id() -> None:
    runtime, _ = _runtime([ProjectSummary(id="project-1", name="Flux", space_id="space-1")])

    resolved, error = await runtime.resolve_space_id("project-1")

    assert (resolved, error) == ("space-1", None)


@pytest.mark.asyncio
async def test_named_project_overrides_personal_space_for_work_item_read() -> None:
    runtime, _ = _runtime(
        [ProjectSummary(id="project-1", name="RAG Workflow Evaluation", space_id="project-space")]
    )
    runtime.scope = ProjectScope(space_id="personal-space", space_type="personal")
    runtime.query = "Liệt kê công việc của project RAG Workflow Evaluation."

    resolved, error = await runtime.resolve_space_id()

    assert (resolved, error) == ("project-space", None)


@pytest.mark.asyncio
async def test_project_id_is_not_accepted_where_space_id_is_required() -> None:
    runtime, _ = _runtime([ProjectSummary(id="project-1", name="Flux", space_id="space-1")])

    resolved, error = await runtime.resolve_project_id("project-1")

    assert resolved is None
    assert error is not None and "project_id" in error


@pytest.mark.asyncio
async def test_member_reads_use_canonical_space_id_at_gateway_seam() -> None:
    runtime, projects = _runtime([ProjectSummary(id="project-1", name="Flux", space_id="space-1")])

    members = await runtime.get_members("space-1")

    assert [member.user_id for member in members] == ["u1"]
    assert projects.member_args == ["space-1"]


@pytest.mark.asyncio
async def test_missing_space_mapping_never_falls_back_to_project_id() -> None:
    runtime, _ = _runtime([ProjectSummary(id="project-1", name="Flux")])

    resolved, error = await runtime.resolve_space_id("project-1")

    assert resolved is None
    assert error is not None and "cannot be used as a Space ID" in error


def test_request_context_cannot_override_verified_space_scope() -> None:
    payload = ChatRequest(
        space_id="space-1",
        space_type="project",
        messages=[{"role": "user", "content": "hello"}],
        context={"space_id": "project-1", "space_type": "project"},
    )
    context = SpaceContext(space_id="space-1", space_type="project", chat_id="chat-1")

    graph_input = build_chat_graph_input(payload, context, [], {})

    assert graph_input["context"].get("space_id") is None
