from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.errors import AgentError


def test_agent_error_maps_timeout_to_retryable_contract() -> None:
    result = AgentResult(
        agent="rag_agent",
        status="error",
        stop_reason="timed_out",
        error_source="upstream_llm",
        error="provider timeout",
    )

    assert result.error_detail == AgentError.from_failure(
        "provider timeout",
        source="upstream_llm",
        stop_reason="timed_out",
    )
    assert result.error_detail.code == "timeout"
    assert result.error_detail.retryable is True
    assert result.error_detail.remediation == "retry"


def test_agent_result_accepts_structured_error_without_flat_message() -> None:
    detail = AgentError(
        code="validation_failure",
        source="internal",
        message="Invalid specialist output",
        remediation="replan",
    )

    result = AgentResult(agent="library_agent", status="error", error_detail=detail)

    assert result.error_detail == detail
    assert result.error is None


def test_agent_result_wraps_artifacts_with_provenance() -> None:
    result = AgentResult(
        agent="rag_agent",
        task_id="task-1",
        artifacts={"verified": True},
    )

    assert len(result.artifact_envelopes) == 1
    envelope = result.artifact_envelopes[0]
    assert envelope.artifact_id == "rag_agent:task-1"
    assert envelope.producer == "rag_agent"
    assert envelope.payload == {"verified": True}
