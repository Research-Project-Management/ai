"""Calibration metrics for classification confidence evaluation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ai.shared.contracts.classification import ClassificationResult


@dataclass(frozen=True)
class CalibrationMetrics:
    """Confidence quality metrics for a labeled classification sample."""

    expected_calibration_error: float
    brier_score: float
    sample_count: int


def measure_calibration(
    samples: Iterable[tuple[float, bool]],
    *,
    bins: int = 10,
) -> CalibrationMetrics:
    """Measure ECE and Brier score from `(confidence, correct)` samples."""
    if bins < 1:
        raise ValueError("bins must be >= 1")
    normalized = [(min(1.0, max(0.0, float(score))), bool(correct)) for score, correct in samples]
    if not normalized:
        return CalibrationMetrics(expected_calibration_error=0.0, brier_score=0.0, sample_count=0)

    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for score, correct in normalized:
        index = min(bins - 1, int(score * bins))
        buckets[index].append((score, correct))

    total = len(normalized)
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_score = sum(score for score, _ in bucket) / len(bucket)
        accuracy = sum(correct for _, correct in bucket) / len(bucket)
        ece += len(bucket) / total * abs(mean_score - accuracy)

    brier = sum((score - float(correct)) ** 2 for score, correct in normalized) / total
    return CalibrationMetrics(
        expected_calibration_error=ece,
        brier_score=brier,
        sample_count=total,
    )


def calibrate_rule_confidence(classification: ClassificationResult) -> ClassificationResult:
    """Map deterministic rule scores to conservative calibrated confidence bands."""
    if "semantic_llm" in classification.task.classification_evidence:
        return classification
    if "fallback" in classification.task.classification_evidence:
        calibrated = 0.7
    elif classification.task.confidence >= 0.6:
        calibrated = 0.85 if classification.task.confidence < 0.75 else 0.95
    else:
        calibrated = classification.task.confidence
    return classification.model_copy(
        update={
            "task": classification.task.model_copy(update={"confidence": calibrated})
        }
    )


__all__ = ["CalibrationMetrics", "calibrate_rule_confidence", "measure_calibration"]
