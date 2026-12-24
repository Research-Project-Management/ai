"""Tests for the single user-facing AI response contract."""

from ai.api.kernel.schemas import ChatResponse
from ai.shared.output.response import compile_response


def test_chat_response_exposes_one_response_contract() -> None:
    response = ChatResponse(
        response=compile_response(
            status="completed",
            content="A concise answer.",
            route="direct",
            outcome="completed",
            trace_id="trace-success",
        )
    )

    assert response.response.status == "completed"
    assert response.response.blocks[0].content == "A concise answer."
    assert response.response.provenance.trace_id == "trace-success"


def test_chat_response_accepts_the_canonical_response_directly() -> None:
    response = ChatResponse(
        response={"status": "interrupted", "kind": "conversation_answer"},
    )

    assert response.response.status == "interrupted"


def test_chat_response_preserves_runtime_metadata_in_canonical_response() -> None:
    response = ChatResponse(
        response=compile_response(
            status="completed",
            content="A concise answer.",
            route="direct",
            outcome="completed",
            stateless=True,
            trace_id="trace-stateless",
        )
    )

    assert response.response.summary == "A concise answer."
    assert response.response.stateless is True
    assert response.response.route == "direct"
    assert response.response.provenance.trace_id == "trace-stateless"


def test_response_kind_is_derived_from_semantic_outcome() -> None:
    assert (
        compile_response(
            content="Cần thêm thông tin.",
            status="completed",
            outcome="needs_clarification",
            route="direct",
        ).kind
        == "clarification"
    )
    assert (
        compile_response(
            content="Không thể thực hiện.",
            status="completed",
            outcome="policy_blocked",
            route="direct",
        ).kind
        == "refusal"
    )
    assert (
        compile_response(
            content="Timeout.",
            status="error",
            outcome="tool_timeout",
            route="orchestrator_timeout",
        ).kind
        == "error"
    )
