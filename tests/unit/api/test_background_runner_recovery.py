"""Failure containment tests for detached orchestrator runs."""

from __future__ import annotations

from typing import Any

import pytest

from ai.api.kernel.lifecycle import runner as runner_module
from ai.api.kernel.lifecycle.runner import BackgroundRunRunner
from ai.api.kernel.streaming.sse import RunSpec


@pytest.mark.asyncio
async def test_detached_runner_closes_stream_as_error_after_graph_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    closed: list[str] = []

    async def broken_graph(_spec: RunSpec):
        yield "run.started", {"trace_id": "trace-1"}
        raise RuntimeError("synthetic graph failure")

    class Hub:
        async def publish(
            self,
            _space_id: str,
            _chat_id: str,
            _run_id: str,
            event_type: str,
            data: dict[str, Any],
        ) -> None:
            events.append((event_type, data))

        async def close(
            self,
            _space_id: str,
            _chat_id: str,
            _run_id: str,
            *,
            status: str,
        ) -> None:
            closed.append(status)

    monkeypatch.setattr(runner_module, "iter_graph_events", broken_graph)
    spec = RunSpec(
        graph=object(),
        graph_input={},
        run_config={},
        specialist_names=frozenset(),
        trace_id="trace-1",
        chat_id="chat-1",
        space_id="space-1",
    )

    await BackgroundRunRunner()._execute(run_id="run-1", hub=Hub(), spec=spec)

    assert [event[0] for event in events] == ["run.started"]
    assert closed == ["error"]
