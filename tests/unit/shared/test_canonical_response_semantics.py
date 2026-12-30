"""Behavioral tests for the canonical response semantic seam."""

from ai.shared.output.response import compile_response, resolve_response_outcome


def test_compile_response_derives_uncertainty_from_outcome() -> None:
    response = compile_response(
        content="Chưa đủ dữ liệu để kết luận.",
        status="completed",
        route="rag_agent",
        outcome="insufficient",
    )

    assert response.kind == "uncertainty"
    assert response.stance == "insufficient_evidence"
    assert response.uncertainty is not None
    assert response.uncertainty.user_action == "provide_source"
    assert response.blocks[0].type == "callout"


def test_compile_response_preserves_follow_up_from_artifacts() -> None:
    response = compile_response(
        content="Bạn muốn dùng IEEE hay APA?",
        status="completed",
        outcome="needs_clarification",
        artifacts={
            "follow_up": {
                "kind": "clarification",
                "question": "Chọn chuẩn trích dẫn",
                "options": ["IEEE", "APA"],
            }
        },
    )

    assert response.follow_up is not None
    assert response.follow_up.kind == "clarification"
    assert response.follow_up.options == ["IEEE", "APA"]


def test_response_outcome_is_shared_by_sync_and_streaming_adapters() -> None:
    assert resolve_response_outcome(status="completed", artifacts={}) == "completed"
    assert (
        resolve_response_outcome(status="completed", artifacts={"answer_outcome": "insufficient"})
        == "abstained"
    )
    assert resolve_response_outcome(status="interrupted", artifacts={}) == "interrupted"
