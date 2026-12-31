"""Transport-neutral execution contract for one orchestrated run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.audit.contracts import RunAuditStore
from ai.observability.metrics import ToolExecutionMetrics
from ai.observability.tracing.trace import RunTraceRecorder
from ai.shared.contracts.history.session import ContextCompactor
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.run_control import (
    RunCancellationRegistry,
    ThreadLease,
    ThreadLeaseStore,
)
from ai.shared.llm.override import LLMOverride
from ai.shared.resilience.concurrency import ConcurrencyPermit
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import TokenBudget, TokenReservation


@dataclass(frozen=True, slots=True)
class RunSpec:
    """All dependencies required to execute one run, independent of HTTP transport."""

    graph: CompiledStateGraph
    graph_input: Any
    run_config: RunnableConfig
    specialist_names: frozenset[str]
    trace_id: str
    chat_id: str
    space_id: str = ""
    cancel_registry: RunCancellationRegistry | None = None
    token_budget: TokenBudget | None = None
    budget_reservation: TokenReservation | None = None
    llm_override: LLMOverride | None = None
    model_binding: ResolvedModelBinding | None = None
    budget_scope: str = ""
    delegation_token: str = ""
    tool_metrics: ToolExecutionMetrics | None = None
    mutation_journal: JournalStore | None = None
    audit_store: RunAuditStore | None = None
    lease: ThreadLease | None = None
    concurrency_permit: ConcurrencyPermit | None = None
    redis_client: Any | None = None
    cache_redis_client: Any | None = None
    compactor: ContextCompactor | None = None
    background_tasks: BackgroundTaskTracker | None = None
    thread_leases: ThreadLeaseStore | None = None
    model_name: str = ""
    stateless: bool = False
    trace_recorder: RunTraceRecorder | None = None
    grounding_required: bool = False
    evidence_scope: str | None = None


__all__ = ["RunSpec"]
