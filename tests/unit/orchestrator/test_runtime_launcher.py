"""Contract tests for runtime admission and transport-neutral launch construction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from langchain_core.runnables import RunnableConfig

from ai.audit.contracts import RunAuditStore
from ai.observability.metrics import ToolExecutionMetrics
from ai.orchestrator.runtime import RuntimeLauncher, acquire_run_slots
from ai.orchestrator.runtime.request import PreparedRun
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.identity.space import SpaceContext
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimitResult
from ai.shared.contracts.run_control import (
    LeaseUnavailableError,
    RunCancellationRegistry,
    ThreadLeaseStore,
)
from ai.shared.contracts.stream import RunStreamHub
from ai.shared.persistence.lease import MemoryLeaseStore
from ai.shared.persistence.run_control import InMemoryRunCancellationRegistry
from ai.shared.persistence.stream_memory import MemoryStreamHub
from ai.shared.resilience.concurrency import RunConcurrencyGate
from ai.shared.resilience.journal_store import MemoryJournal
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import InMemoryTokenBudget, TokenBudget


def _prepared(space: SpaceContext) -> PreparedRun:
    return PreparedRun(
        space=space,
        limit_result=RateLimitResult(allowed=True, limit=10, remaining=9, reset_after_seconds=60),
        run_config=cast(RunnableConfig, {"configurable": {"thread_id": space.chat_id}}),
        llm_override=None,
        model_binding=ResolvedModelBinding(
            source="platform",
            role="default",
            model="test-model",
            provider="test-provider",
        ),
        budget_scope=space.space_id,
        graph=cast(Any, object()),
        graph_input={"messages": []},
        stateless=False,
    )


def _resources(
    *,
    leases: ThreadLeaseStore,
    gate: RunConcurrencyGate,
    token_budget: TokenBudget,
) -> Any:
    return SimpleNamespace(
        agent_registry=AgentRegistry(),
        byok_budget=token_budget,
        tool_metrics=ToolExecutionMetrics(),
        audit_store=cast(RunAuditStore, None),
        redis_client=None,
        cache_redis_client=None,
        compactor=None,
        background_tasks=BackgroundTaskTracker(),
        thread_leases=leases,
        stream_hub=cast(RunStreamHub, MemoryStreamHub()),
        concurrency_gate=gate,
        settings=Settings(),
    )


@pytest.mark.asyncio
async def test_acquire_run_slots_rolls_back_permit_when_lease_store_is_unavailable() -> None:
    class _UnavailableLeaseStore:
        async def acquire(self, space_id: str, thread_id: str) -> Any:
            del space_id, thread_id
            raise LeaseUnavailableError("lease backend unavailable")

    gate = RunConcurrencyGate(max_global=1, max_per_space=1)
    space = SpaceContext(space_id="sp-runtime", space_type="project", chat_id="chat-runtime")

    with pytest.raises(LeaseUnavailableError):
        await acquire_run_slots(
            gate,
            cast(ThreadLeaseStore, _UnavailableLeaseStore()),
            space,
            stateless=False,
        )

    assert gate.active_global == 0
    permit = await gate.acquire(space.space_id)
    await permit.release()


@pytest.mark.asyncio
async def test_runtime_launcher_builds_spec_from_one_canonical_space_context() -> None:
    space = SpaceContext(
        space_id="sp-runtime",
        space_type="project",
        chat_id="chat-runtime",
        trace_id="trace-runtime",
        delegation_token="delegation-runtime",
    )
    gate = RunConcurrencyGate(max_global=1, max_per_space=1)
    leases = MemoryLeaseStore(ttl_seconds=30)
    budget = InMemoryTokenBudget()
    resources = _resources(leases=leases, gate=gate, token_budget=budget)
    permit = await gate.acquire(space.space_id)
    lease = await leases.acquire(space.space_id, space.chat_id)
    cancel_registry: RunCancellationRegistry = InMemoryRunCancellationRegistry()
    prepared = _prepared(space)

    spec = RuntimeLauncher().build_spec(
        resources,
        prepared,
        lease=lease,
        permit=permit,
        cancel_registry=cancel_registry,
        token_budget=budget,
        mutation_journal=cast(JournalStore, MemoryJournal()),
    )

    assert spec.space_id == space.space_id
    assert spec.chat_id == space.chat_id
    assert spec.trace_id == space.trace_id
    assert spec.delegation_token == "delegation-runtime"
    assert spec.budget_scope == space.space_id
    assert spec.token_budget is budget

    await lease.release()
    await permit.release()
