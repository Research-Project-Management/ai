"""Regression tests for live benchmark environment-failure classification."""

from __future__ import annotations

from evals.live.runner import _provider_quota_blocked


def test_provider_quota_detector_matches_upstream_payload_markers() -> None:
    assert _provider_quota_blocked(
        status_code=200,
        body={"error": {"code": "window_quota_exceeded"}},
        raw_text="",
    )
    assert _provider_quota_blocked(
        status_code=200,
        body={},
        raw_text="model_temporarily_unavailable",
    )
    assert _provider_quota_blocked(status_code=429, body={}, raw_text="")


def test_provider_quota_detector_does_not_classify_normal_response_as_blocked() -> None:
    assert not _provider_quota_blocked(
        status_code=200,
        body={"answer": "grounded response"},
        raw_text='{"answer":"grounded response"}',
    )
