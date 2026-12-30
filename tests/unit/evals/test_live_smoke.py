"""Provider availability classification for the real-provider RAG smoke runner."""

from __future__ import annotations

import asyncio

from evals.rag.run_live_smoke import _is_provider_blocked, _run_async


def test_provider_quota_is_environment_blocked() -> None:
    assert _is_provider_blocked(RuntimeError("429 window_quota_exceeded")) is True
    assert _is_provider_blocked(RuntimeError("402 Insufficient Balance")) is True


def test_application_error_is_not_environment_blocked() -> None:
    assert _is_provider_blocked(RuntimeError("citation contract violated")) is False


def test_windows_smoke_runner_uses_selector_event_loop(monkeypatch) -> None:
    monkeypatch.setattr("evals.rag.run_live_smoke.sys.platform", "win32")

    async def current_loop_name() -> str:
        return type(asyncio.get_running_loop()).__name__

    assert _run_async(current_loop_name()) == "_WindowsSelectorEventLoop"
