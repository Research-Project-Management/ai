from langchain_core.messages import HumanMessage

from ai.orchestrator.governance.guards.language import LanguageIntegrityGuard
from ai.shared.contracts.output import DraftOutput


async def test_language_guard_marks_chinese_draft_for_english_request() -> None:
    draft = await LanguageIntegrityGuard().validate(
        DraftOutput(content="该研究没有报告样本量。"),
        {"messages": [HumanMessage(content="What is the sample size?")]},
        {},
    )

    assert draft.artifacts["language_validation"] == {
        "expected": "latin",
        "observed": "zh",
        "passed": False,
    }


async def test_language_guard_allows_vietnamese_draft_for_vietnamese_request() -> None:
    draft = await LanguageIntegrityGuard().validate(
        DraftOutput(content="Tôi chưa có đủ bằng chứng để kết luận."),
        {"messages": [HumanMessage(content="Kết quả là gì?")]},
        {},
    )

    assert draft.artifacts["language_validation"]["passed"] is True


async def test_language_guard_allows_explicit_translation_target() -> None:
    draft = await LanguageIntegrityGuard().validate(
        DraftOutput(content="The data is not yet sufficient to draw a conclusion."),
        {"messages": [HumanMessage(content="Dịch sang tiếng Anh: dữ liệu chưa đủ.")]},
        {},
    )

    assert draft.artifacts["language_validation"]["passed"] is True
