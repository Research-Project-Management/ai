import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from ai.orchestrator.pipeline.execution.policy import (
    RetryPolicy,
    TimeoutPolicy,
    task_attempt_key,
    task_idempotency_key,
)
from ai.orchestrator.pipeline.execution.workers.invoke import make_specialist_node
from ai.orchestrator.runtime import advance_runtime
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.errors import BackendGatewayError
from ai.shared.contracts.workflow.runtime import RuntimeSnapshot, RuntimeTransitionError
from ai.shared.resilience.timeout.contracts import TimeoutBudget, TimeoutScope
from ai.shared.resilience.timeout.propagation import attach_budget


def test_runtime_lifecycle_rejects_skipping_execution_phase() -> None:
    snapshot = RuntimeSnapshot.start("run-1")

    with pytest.raises(RuntimeTransitionError):
        snapshot.transition("completed")


def test_runtime_lifecycle_emits_audit_event() -> None:
    snapshot, event = advance_runtime(
        RuntimeSnapshot.start("run-1"),
        run_id="run-1",
        phase="planning",
        sequence=2,
        round_index=1,
    )

    assert snapshot.phase == "planning"
    assert event.name == "runtime.planning"
    assert event.sequence == 2


def test_runtime_lifecycle_bridges_direct_completion_through_synthesis() -> None:
    snapshot, event = advance_runtime(
        RuntimeSnapshot.start("run-1"),
        run_id="run-1",
        phase="completed",
        reason="direct answer validated",
    )

    assert snapshot.phase == "completed"
    assert snapshot.state_version == 3
    assert event.name == "runtime.completed"


def test_runtime_lifecycle_normalizes_checkpointed_snapshot_dict() -> None:
    snapshot, event = advance_runtime(
        RuntimeSnapshot.start("run-1").model_dump(),
        run_id="run-1",
        phase="dispatched",
    )

    assert snapshot.phase == "dispatched"
    assert event.run_id == "run-1"


def test_retry_policy_is_bounded_and_deterministic() -> None:
    policy = RetryPolicy(max_attempts=2, base_delay_seconds=2.0, max_delay_seconds=3.0)
    result = AgentResult(
        agent="research",
        status="error",
        stop_reason="timed_out",
    )

    assert policy.can_retry(result, attempt=1)
    assert not policy.can_retry(result, attempt=2)
    assert policy.delay_seconds(attempt=2) == 3.0


def test_attempt_key_is_stable_and_scoped_by_attempt() -> None:
    first = task_attempt_key("run-1", "task-1", 1)

    assert first == task_attempt_key("run-1", "task-1", 1)
    assert first != task_attempt_key("run-1", "task-1", 2)


def test_task_idempotency_key_is_stable_across_retries() -> None:
    first_attempt = task_idempotency_key("run-1", "task-1")
    retry_attempt = task_idempotency_key("run-1", "task-1")

    assert first_attempt == retry_attempt
    assert first_attempt != task_idempotency_key("run-1", "task-2")


def test_timeout_policy_returns_remaining_deadline() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    deadline = TimeoutPolicy(task_seconds=10).deadline(now=now, scope="task")

    assert deadline == now + timedelta(seconds=10)
    assert TimeoutPolicy.remaining_seconds(deadline, now=now + timedelta(seconds=3)) == 7.0


@pytest.mark.asyncio
async def test_specialist_retries_retryable_failure_once() -> None:
    calls = 0
    idempotency_keys: list[str] = []
    attempt_keys: list[str] = []

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        idempotency_keys.append(str(_config["configurable"]["idempotency_key"]))
        attempt_keys.append(str(_config["configurable"]["runtime_attempt_key"]))
        if calls == 1:
            raise TimeoutError("temporary provider timeout")
        return {"content": "recovered"}

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0),
    )

    result = await node(
        {"active_task_id": "task-1"},
        {"configurable": {"thread_id": "run-1"}},
    )

    assert calls == 2
    assert idempotency_keys[0] == idempotency_keys[1]
    assert attempt_keys[0] != attempt_keys[1]
    assert result["agent_outputs"][0].status == "ok"
    assert result["agent_outputs"][0].task_id == "task-1"


@pytest.mark.asyncio
async def test_specialist_does_not_retry_non_retryable_failure() -> None:
    calls = 0

    async def handler(_state: dict[str, Any], _config: object) -> dict[str, str]:
        nonlocal calls
        calls += 1
        raise ValueError("invalid request")

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0),
    )

    result = await node({"active_task_id": "task-1"}, {})

    assert calls == 1
    assert result["agent_outputs"][0].status == "error"


@pytest.mark.asyncio
async def test_specialist_does_not_retry_provider_rate_limit() -> None:
    calls = 0

    class _RateLimitError(RuntimeError):
        status_code = 429

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        raise _RateLimitError("provider window exhausted")

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0),
    )

    result = await node({"active_task_id": "task-rate-limit"}, {})

    assert calls == 1
    assert result["agent_outputs"][0].error_detail is not None
    assert result["agent_outputs"][0].error_detail.retryable is False


@pytest.mark.asyncio
async def test_specialist_does_not_start_after_request_deadline() -> None:
    calls = 0

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"content": "too late"}

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0),
    )

    result = await node(
        {"active_task_id": "task-1"},
        {
            "configurable": {
                "thread_id": "run-1",
                "timeout_budget": TimeoutBudget(time.monotonic() - 1, TimeoutScope.REQUEST),
            }
        },
    )

    assert calls == 0
    assert result["agent_outputs"][0].stop_reason == "timed_out"


@pytest.mark.asyncio
async def test_specialist_skips_backoff_when_deadline_cannot_fit_retry() -> None:
    calls = 0

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        raise TimeoutError("temporary timeout")

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=1),
    )

    started = time.monotonic()
    result = await node(
        {"active_task_id": "task-1"},
        attach_budget({"configurable": {"thread_id": "run-1"}}, 0.05),
    )

    assert calls == 1
    assert time.monotonic() - started < 0.25
    assert result["agent_outputs"][0].status == "error"


@pytest.mark.parametrize(
    "transient_error",
    [httpx.ConnectError("connection lost"), BackendGatewayError(503, "backend unavailable")],
)
@pytest.mark.asyncio
async def test_specialist_retries_transient_transport_errors(transient_error: Exception) -> None:
    calls = 0

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise transient_error
        return {"content": "recovered"}

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0),
    )

    result = await node({"active_task_id": "task-1"}, {})

    assert calls == 2
    assert result["agent_outputs"][0].status == "ok"


@pytest.mark.asyncio
async def test_specialist_does_not_retry_backend_authentication_error() -> None:
    calls = 0
    auth_error = httpx.HTTPStatusError(
        "unauthorized",
        request=httpx.Request("POST", "https://backend.example/tool"),
        response=httpx.Response(401),
    )

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        raise auth_error

    node = make_specialist_node(
        AgentDefinition(name="research", description="research", handler=handler),
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0),
    )

    result = await node({"active_task_id": "task-1"}, {})

    assert calls == 1
    assert result["agent_outputs"][0].error_detail is not None
    assert result["agent_outputs"][0].error_detail.retryable is False
