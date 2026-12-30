"""Contract tests for the shared domain-agent runtime seam."""

from typing import Any, cast

import pytest
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from ai.shared.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.shared.contracts.agents.handoff import AgentHandoff
from ai.shared.contracts.agents.invocation import project_agent_state
from ai.shared.contracts.agents.result import AgentResult


class _WorkflowStub:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result

    async def ainvoke(self, _input: dict[str, Any], *, config: object) -> dict[str, Any]:
        return self.result


def _state() -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content="find the answer")],
        "context": {"space_id": "space-1", "space_type": "personal"},
    }


@pytest.mark.asyncio
async def test_runtime_maps_successful_workflow_to_agent_result() -> None:
    workflow = _WorkflowStub({"final_answer": "grounded answer", "step": 1})
    definition = build_tool_agent_entrypoint(
        name="test_agent",
        description="test agent",
        capabilities=("search",),
        timeout_seconds=5,
        workflow=cast(CompiledStateGraph, workflow),
        empty_query_message="missing query",
    )

    result = await definition.handler(_state(), {})

    assert isinstance(result, AgentResult)
    assert result.status == "ok"
    assert result.stop_reason == "completed"
    assert result.content == "grounded answer"


@pytest.mark.asyncio
async def test_runtime_preserves_workflow_error_semantics() -> None:
    workflow = _WorkflowStub(
        {"status": "error", "error": "retrieval unavailable", "final_answer": ""}
    )
    definition = build_tool_agent_entrypoint(
        name="test_agent",
        description="test agent",
        capabilities=(),
        timeout_seconds=5,
        workflow=cast(CompiledStateGraph, workflow),
        empty_query_message="missing query",
    )

    result = await definition.handler(_state(), {})

    assert result.status == "error"
    assert result.stop_reason == "error"
    assert result.error_source == "internal"
    assert result.error == "retrieval unavailable"
    assert result.error_detail is not None
    assert result.error_detail.code == "internal_failure"
    assert result.error_detail.remediation == "inspect"
    assert result.is_final is False


@pytest.mark.asyncio
async def test_runtime_marks_empty_query_as_internal_error() -> None:
    workflow = _WorkflowStub({})
    definition = build_tool_agent_entrypoint(
        name="test_agent",
        description="test agent",
        capabilities=(),
        timeout_seconds=5,
        workflow=cast(CompiledStateGraph, workflow),
        empty_query_message="missing query",
    )

    result = await definition.handler(
        {"context": {"space_id": "space-1", "space_type": "personal"}}, {}
    )

    assert result.status == "error"
    assert result.stop_reason == "error"
    assert result.error_source == "internal"
    assert result.error == "empty query"
    assert result.error_detail is not None
    assert result.error_detail.code == "empty_query"


def test_agent_invocation_projection_excludes_root_control_state() -> None:
    projected = project_agent_state(
        {
            "messages": [HumanMessage(content="request")],
            "context": {"locale": "vi"},
            "routing_decision": {"mode": "agent"},
            "delegation_plan": {"targets": ["rag"]},
            "usage": {"total_tokens": 999},
            "harness_profile": {"scope_airgap": True},
            "classification_result": {"intent": "research"},
        },
        active_agent="rag",
        active_task_id="task-1",
        active_source_ids=("source-1",),
        active_target_urls=(),
        active_instruction="retrieve evidence",
        handoff=AgentHandoff(
            task_id="task-1",
            source_agent="orchestrator",
            target_agent="rag",
            status="in_progress",
            output="prior findings",
        ),
    )

    assert projected["active_agent"] == "rag"
    assert projected["active_instruction"] == "retrieve evidence"
    assert projected["context"] == {"locale": "vi"}
    assert "routing_decision" not in projected
    assert "delegation_plan" not in projected
    assert "usage" not in projected
    assert projected["harness_profile"] == {"scope_airgap": True}
    assert projected["handoff"].target_agent == "rag"
    assert "classification_result" not in projected
