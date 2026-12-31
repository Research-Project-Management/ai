from ai.orchestrator.governance.grounding import release_answer


def test_required_grounding_abstains_when_route_or_evidence_is_missing() -> None:
    content, citations, grounded = release_answer(
        required=True,
        scope="space",
        route="answer",
        content="unsupported answer",
        citations=[],
    )
    assert grounded is False
    assert citations == []
    assert content == (
        "Kết luận: Chưa đủ bằng chứng để trả lời chắc chắn.\n"
        "Thiếu: nguồn tài liệu phù hợp.\n"
        "Tiếp theo: thêm tài liệu hoặc mở rộng phạm vi tìm kiếm."
    )


def test_required_grounding_releases_evidence_specialist_output() -> None:
    content, citations, grounded = release_answer(
        required=True,
        scope="space",
        route="rag_agent",
        content="supported answer",
        citations=[{"source_id": "paper-1", "title": "Paper"}],
    )
    assert grounded is True
    assert content == "supported answer"
    assert citations[0]["source_id"] == "paper-1"
