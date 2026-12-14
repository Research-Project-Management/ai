from ai.shared.resilience.metrics import (
    ClassificationMetrics,
    compare_classification_drift,
    jensen_shannon_divergence,
)


def test_classification_metrics_expose_quality_distributions() -> None:
    metrics = ClassificationMetrics()
    metrics.record(
        confidence=0.9,
        ambiguity="clear",
        risk_level="read",
        requires_approval=False,
        intent="research",
        domains=("library",),
        disposition="execute",
        topology="single_agent",
        context_fact_count=3,
    )

    quality = metrics.quality_snapshot()

    assert quality["sample_count"] == 1
    assert quality["mean_confidence"] == 0.9
    assert quality["mean_context_fact_count"] == 3.0
    assert quality["distributions"]["intent"] == {"research": 1}


def test_drift_comparison_flags_shifted_intent_distribution() -> None:
    report = compare_classification_drift(
        {"intent": {"research": 100}},
        {"intent": {"manage_project": 100}},
    )

    assert report["drift_detected"] is True
    assert report["drifted_dimensions"] == ["intent"]


def test_identical_distributions_have_zero_divergence() -> None:
    assert jensen_shannon_divergence({"research": 3}, {"research": 3}) == 0.0
