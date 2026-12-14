from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ai.orchestrator.pipeline.worker.invocation import make_specialist_node
from ai.orchestrator.runtime.idempotency import task_attempt_key
from ai.orchestrator.runtime.retry import RetryPolicy
from ai.orchestrator.runtime.timeout import TimeoutPolicy
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.runtime import RuntimeSnapshot, RuntimeTransitionError
from ai.shared.workflow.runtime import advance_runtime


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


def test_timeout_policy_returns_remaining_deadline() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    deadline = TimeoutPolicy(task_seconds=10).deadline(now=now, scope="task")

    assert deadline == now + timedelta(seconds=10)
    assert TimeoutPolicy.remaining_seconds(deadline, now=now + timedelta(seconds=3)) == 7.0


@pytest.mark.asyncio
async def test_specialist_retries_retryable_failure_once() -> None:
    calls = 0
    idempotency_keys: list[str] = []

    async def handler(_state: dict[str, Any], _config: dict[str, Any]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        idempotency_keys.append(str(_config["configurable"]["idempotency_key"]))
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
    assert idempotency_keys[0] != idempotency_keys[1]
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
