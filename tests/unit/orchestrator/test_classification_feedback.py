from __future__ import annotations

import pytest
from scripts.ingest_classification_feedback import _validate


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "request_id": "trace-1",
        "classifier_version": "rules-v2",
        "predicted_intent": "manage_project",
        "predicted_domain": "project",
        "predicted_risk": "write",
        "predicted_approval": True,
        "gold_intent": "manage_project",
        "gold_domain": "project",
        "gold_risk": "write",
        "gold_approval": True,
    }
    record.update(overrides)
    return record


def test_feedback_rejects_raw_user_content() -> None:
    with pytest.raises(ValueError, match="raw content fields"):
        _validate(_record(text="secret user request"), 1)


def test_feedback_rejects_unsafe_gold_approval() -> None:
    with pytest.raises(ValueError, match="require approval"):
        _validate(_record(gold_approval=False), 1)


def test_feedback_accepts_complete_privacy_safe_record() -> None:
    _validate(_record(), 1)


def test_production_feedback_requires_reviewer_metadata() -> None:
    with pytest.raises(ValueError, match="reviewer_id"):
        _validate(_record(), 1, require_review=True)

    _validate(
        _record(reviewer_id="reviewer-1", reviewed_at="2026-12-12T00:00:00Z"),
        1,
        require_review=True,
    )
