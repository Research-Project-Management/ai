"""Tests for load-benchmark failure containment."""

import asyncio
from typing import Self

import pytest
from evals.bench.sse_load_bench import _run_one_sse


class _HangingStream:
    status_code = 200

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def aiter_lines(self):
        await asyncio.sleep(1)
        yield "data: never"


class _HangingClient:
    def stream(self, *_args: object, **_kwargs: object) -> _HangingStream:
        return _HangingStream()


@pytest.mark.asyncio
async def test_load_benchmark_converts_stalled_request_to_failure() -> None:
    result = await _run_one_sse(
        _HangingClient(),
        idx=1,
        api_key="test-key",
        timeout_seconds=0.01,
    )

    assert result.status_code == 0
    assert result.error == "TimeoutError: request exceeded 0.01s"
