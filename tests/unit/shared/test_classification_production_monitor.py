from scripts.monitor_classification_production import aggregate_window, compare_windows


def _snapshot(worker_id: str, intent: str, observed_at: str) -> dict[str, object]:
    return {
        "worker_id": worker_id,
        "observed_at": observed_at,
        "quality": {
            "sample_count": 10,
            "mean_confidence": 0.8,
            "mean_context_fact_count": 2.0,
            "distributions": {"intent": {intent: 10}},
        },
    }


def test_aggregate_window_uses_latest_snapshot_per_worker() -> None:
    window = aggregate_window(
        [
            _snapshot("worker-1", "research", "2026-12-12T00:00:00+00:00"),
            _snapshot("worker-1", "manage_project", "2026-12-12T01:00:00+00:00"),
            _snapshot("worker-2", "research", "2026-12-12T01:00:00+00:00"),
        ],
        window_id="current",
    )

    assert window["sample_count"] == 20
    assert window["distributions"] == {"intent": {"manage_project": 10, "research": 10}}


def test_compare_windows_requests_review_on_drift() -> None:
    baseline = aggregate_window(
        [_snapshot("worker-1", "research", "2026-12-12T00:00:00+00:00")], window_id="baseline"
    )
    current = aggregate_window(
        [_snapshot("worker-1", "manage_project", "2026-12-12T01:00:00+00:00")], window_id="current"
    )

    report = compare_windows(baseline, current, 0.1)

    assert report["action"] == "review"
    assert report["drift_detected"] is True
