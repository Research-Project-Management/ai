"""Provider availability classification for the real-provider RAG smoke runner."""

from __future__ import annotations

from evals.rag.run_live_smoke import _is_provider_blocked


def test_provider_quota_is_environment_blocked() -> None:
    assert _is_provider_blocked(RuntimeError("429 window_quota_exceeded")) is True


def test_application_error_is_not_environment_blocked() -> None:
    assert _is_provider_blocked(RuntimeError("citation contract violated")) is False
