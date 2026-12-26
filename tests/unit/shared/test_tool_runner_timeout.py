import asyncio

import httpx
import pytest

from ai.shared.contracts.errors import BackendGatewayError
from ai.shared.resilience.tool_runner import execute_tool_safely


@pytest.mark.asyncio
async def test_tool_retries_share_one_total_timeout_budget() -> None:
    calls = 0

    async def tool() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary failure")
        await asyncio.sleep(0.2)
        return "too late"

    with pytest.raises(TimeoutError):
        await execute_tool_safely(
            tool,
            timeout_seconds=1.0,
            total_timeout_seconds=0.05,
            max_retries=1,
            retry_base_delay_seconds=0.0,
        )

    assert calls == 2


@pytest.mark.asyncio
async def test_tool_does_not_retry_when_backoff_would_exhaust_deadline() -> None:
    calls = 0

    async def tool() -> str:
        nonlocal calls
        calls += 1
        raise OSError("temporary failure")

    with pytest.raises(OSError, match="temporary failure"):
        await execute_tool_safely(
            tool,
            timeout_seconds=1.0,
            total_timeout_seconds=0.02,
            max_retries=1,
            retry_base_delay_seconds=0.1,
        )

    assert calls == 1


@pytest.mark.asyncio
async def test_tool_with_exhausted_total_timeout_never_starts() -> None:
    calls = 0

    async def tool() -> str:
        nonlocal calls
        calls += 1
        return "unexpected"

    with pytest.raises(TimeoutError):
        await execute_tool_safely(
            tool,
            total_timeout_seconds=0.0,
            max_retries=1,
        )

    assert calls == 0


@pytest.mark.asyncio
async def test_tool_retries_transient_http_and_backend_errors() -> None:
    for transient_error in (
        httpx.ConnectError("connection lost"),
        BackendGatewayError(503, "backend unavailable"),
    ):
        calls = 0

        async def tool(_error: Exception = transient_error) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _error
            return "recovered"

        result = await execute_tool_safely(tool, max_retries=1)

        assert result == "recovered"
        assert calls == 2


@pytest.mark.asyncio
async def test_tool_does_not_retry_auth_or_invalid_request_status() -> None:
    for status_code in (400, 401, 403):
        calls = 0
        error = httpx.HTTPStatusError(
            f"HTTP {status_code}",
            request=httpx.Request("POST", "https://backend.example/tool"),
            response=httpx.Response(status_code),
        )

        async def tool(_error: httpx.HTTPStatusError = error) -> str:
            nonlocal calls
            calls += 1
            raise _error

        with pytest.raises(httpx.HTTPStatusError):
            await execute_tool_safely(tool, max_retries=3)

        assert calls == 1
