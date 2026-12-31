"""Tests for the provider-neutral user-facing answer projection."""

from ai.shared.output.projector import project_answer


def test_projector_builds_the_single_response_contract() -> None:
    answer = project_answer(
        content="Kết luận ngắn gọn.",
        status="completed",
        citations=({"title": "Nguồn A", "url": "https://example.com"},),
    )

    assert answer.kind == "research_answer"
    assert answer.stance == "supported"
    assert answer.summary == "Kết luận ngắn gọn."
    assert answer.blocks[0].type == "paragraph"
    assert answer.citations[0]["id"] == "cite_1"


def test_projector_marks_missing_evidence_without_inventing_claims() -> None:
    answer = project_answer(
        content="Chưa đủ dữ liệu để kết luận.",
        status="completed",
        artifacts={"answer_outcome": "insufficient"},
    )

    assert answer.stance == "insufficient_evidence"
    assert answer.blocks[0].type == "callout"
    assert answer.uncertainty is not None
    assert answer.uncertainty.user_action == "provide_source"
    assert answer.claims == []


def test_projector_links_only_known_citations_to_explicit_claims() -> None:
    answer = project_answer(
        content="Kết quả có nguồn.",
        status="completed",
        citations=({"id": "source_a", "title": "Nguồn A"},),
        artifacts={
            "claims": [
                {
                    "id": "claim_1",
                    "text": "Một claim có thể kiểm tra.",
                    "support": "supported",
                    "citation_ids": ["source_a", "unknown"],
                }
            ]
        },
    )

    assert answer.claims[0].citation_ids == ["source_a"]


def test_projector_uses_verification_groundedness_as_the_canonical_signal() -> None:
    answer = project_answer(
        content="Một câu trả lời trực tiếp đã được kiểm tra.",
        status="completed",
        artifacts={"verification": {"grounded": True}},
    )

    assert answer.quality.grounded is True


def test_projector_does_not_promote_unverified_citations_to_groundedness() -> None:
    answer = project_answer(
        content="Nguồn chưa được verifier chấp thuận.",
        status="completed",
        citations=({"title": "Nguồn A"},),
        artifacts={"verification": {"grounded": False}},
    )

    assert answer.quality.grounded is False
