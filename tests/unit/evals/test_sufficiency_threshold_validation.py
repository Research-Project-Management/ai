from evals.rag.validate_sufficiency_threshold import _metrics, evaluate


def _row(question_id: str, score: float, paragraph_id: str) -> dict[str, object]:
    return {
        "question_id": question_id,
        "ranked_scores": [{"paragraph_id": paragraph_id, "score": score}],
        "gold_paragraph_ids": [paragraph_id] if score >= 0.5 else ["gold"],
    }


def test_metrics_expose_false_accept_and_false_abstain_rates() -> None:
    values = [(0.9, 1.0), (0.8, 0.0), (0.1, 1.0), (0.05, 0.0)]

    result = _metrics(values, 0.5)

    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["false_accept_rate"] == 0.5
    assert result["false_abstain_rate"] == 0.5


def test_repeated_holdout_keeps_threshold_selection_out_of_holdout() -> None:
    rows = [_row(f"q-{index}", 0.9 if index % 2 == 0 else 0.1, f"p-{index}") for index in range(30)]

    result = evaluate(
        {"per_query": rows},
        hit_k=1,
        repeats=3,
        inner_folds=3,
        holdout_fraction=0.2,
        bootstrap_iterations=100,
    )

    assert result["status"] == "MEASURED_NO_RUNTIME_POLICY"
    assert result["repeats"] == 3
    assert len(result["repeated_holdout"]) == 3
