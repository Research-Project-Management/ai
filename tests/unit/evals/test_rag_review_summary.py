from evals.rag.summarize_reviews import REVIEW_FIELDS, summarize


def _review(value: str | None) -> dict[str, str | None]:
    return {field: value for field in REVIEW_FIELDS}


def test_summary_does_not_impute_missing_human_labels() -> None:
    report = summarize(
        [{"blind_id": "x", "reviews": {"reviewer_a": _review(None), "reviewer_b": _review(None)}}]
    )

    assert report["status"] == "INCOMPLETE"
    assert report["complete_paired_items"] == 0
    assert report["metrics"]["answer_correctness"]["paired"] == 0


def test_summary_reports_agreement_and_disagreement() -> None:
    report = summarize(
        [
            {
                "blind_id": "x",
                "reviews": {"reviewer_a": _review("yes"), "reviewer_b": _review("yes")},
            },
            {
                "blind_id": "y",
                "reviews": {"reviewer_a": _review("yes"), "reviewer_b": _review("no")},
            },
        ]
    )

    assert report["status"] == "READY_FOR_ADJUDICATION"
    assert report["complete_paired_items"] == 2
    assert report["metrics"]["answer_correctness"]["paired"] == 2
    assert report["metrics"]["answer_correctness"]["exact_agreement"] == 0.5
    assert len(report["disagreements"]) == len(REVIEW_FIELDS)
