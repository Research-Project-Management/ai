"""Regression tests for live eval runners and provider-blocked classification."""

from __future__ import annotations

import asyncio

import pytest
from evals.live.runner import _chat_request_payload, _provider_quota_blocked
from evals.rag.run_live_smoke import _is_provider_blocked, _run_async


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


def test_live_chat_payload_keeps_required_space_type() -> None:
    payload = _chat_request_payload(
        space_id="eval-space",
        chat_id="eval-chat",
        messages=[{"role": "user", "content": "hello"}],
        context={"harness_profile": "full"},
        intent_hint="answer",
    )

    assert payload["space_type"] == "project"
    assert payload["intent_hint"] == "answer"


def test_provider_quota_is_environment_blocked() -> None:
    assert _is_provider_blocked(RuntimeError("429 window_quota_exceeded")) is True
    assert _is_provider_blocked(RuntimeError("402 Insufficient Balance")) is True


def test_application_error_is_not_environment_blocked() -> None:
    assert _is_provider_blocked(RuntimeError("citation contract violated")) is False


def test_windows_smoke_runner_uses_selector_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evals.rag.run_live_smoke.sys.platform", "win32")

    async def current_loop_name() -> str:
        return type(asyncio.get_running_loop()).__name__

    assert _run_async(current_loop_name()).endswith("SelectorEventLoop")
