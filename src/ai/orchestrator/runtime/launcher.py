"""Runtime run construction and detached launch orchestration."""

from __future__ import annotations

from typing import Any, Protocol

from ai.audit.contracts import RunAuditStore
from ai.observability.metrics import ToolExecutionMetrics
from ai.orchestrator.runtime.admission import acquire_run_slots
from ai.orchestrator.runtime.background import BackgroundRunRunner, EventStreamFactory
from ai.orchestrator.runtime.request import (
    PreparedRun,
    effective_token_budget,
    release_budget_reservation,
)
from ai.orchestrator.runtime.spec import RunSpec
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.history.session import ContextCompactor
from ai.shared.contracts.run_control import RunCancellationRegistry, ThreadLeaseStore
from ai.shared.contracts.stream import RunStreamHub
from ai.shared.resilience.concurrency import ConcurrencyGate, ConcurrencyPermit
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import TokenBudget


class RuntimeResources(Protocol):
    """Minimal infrastructure port required to construct and launch a run."""

    @property
    def agent_registry(self) -> AgentRegistry: ...
    @property
    def byok_budget(self) -> TokenBudget: ...
    @property
    def tool_metrics(self) -> ToolExecutionMetrics: ...
    @property
    def audit_store(self) -> RunAuditStore: ...
    @property
    def redis_client(self) -> Any | None: ...
    @property
    def cache_redis_client(self) -> Any | None: ...
    @property
    def compactor(self) -> ContextCompactor: ...
    @property
    def background_tasks(self) -> BackgroundTaskTracker: ...
    @property
    def thread_leases(self) -> ThreadLeaseStore: ...
    @property
    def stream_hub(self) -> RunStreamHub: ...
    @property
    def concurrency_gate(self) -> ConcurrencyGate: ...
    @property
    def settings(self) -> Settings: ...


class RuntimeLauncher:
    """Build and launch runtime runs without depending on API transport types."""

    def build_spec(
        self,
        resources: RuntimeResources,
        prepared: PreparedRun,
        *,
        lease: Any,
        permit: ConcurrencyPermit,
        cancel_registry: RunCancellationRegistry,
        token_budget: TokenBudget,
        mutation_journal: JournalStore,
    ) -> RunSpec:
        """Assemble the transport-neutral runtime spec from prepared input and resources."""
        envelope = prepared.input_envelope
        return RunSpec(
            graph=prepared.graph,
            graph_input=prepared.graph_input,
            run_config=prepared.run_config,
            specialist_names=resources.agent_registry.names,
            trace_id=prepared.space.trace_id,
            space_id=prepared.space.space_id,
            chat_id=prepared.space.chat_id,
            lease=lease,
            concurrency_permit=permit,
            cancel_registry=cancel_registry,
            token_budget=effective_token_budget(
                token_budget, prepared.llm_override, resources.byok_budget
            ),
            budget_reservation=prepared.budget_reservation,
            llm_override=prepared.llm_override,
            model_binding=prepared.model_binding,
            budget_scope=prepared.budget_scope,
            delegation_token=prepared.space.delegation_token.get_secret_value(),
            tool_metrics=resources.tool_metrics,
            mutation_journal=mutation_journal,
            audit_store=resources.audit_store,
            redis_client=resources.redis_client,
            cache_redis_client=resources.cache_redis_client,
            compactor=resources.compactor,
            background_tasks=resources.background_tasks,
            thread_leases=resources.thread_leases,
            model_name=str(resources.settings.llm.model),
            stateless=prepared.stateless,
            grounding_required=bool(
                envelope and envelope.request_context.get("grounding_required") is True
            ),
            evidence_scope=(
                str(envelope.request_context.get("evidence_scope") or "space")
                if envelope
                else None
            ),
        )

    async def start_background(
        self,
        resources: RuntimeResources,
        prepared: PreparedRun,
        *,
        cancel_registry: RunCancellationRegistry,
        token_budget: TokenBudget,
        mutation_journal: JournalStore,
        event_stream: EventStreamFactory,
    ) -> tuple[str, RunSpec]:
        """Acquire runtime resources, construct a spec, and launch a detached run."""
        lease, permit = await acquire_run_slots(
            resources.concurrency_gate,
            resources.thread_leases,
            prepared.space,
            stateless=prepared.stateless,
        )
        try:
            await cancel_registry.clear(prepared.space.space_id, prepared.space.chat_id)
            spec = self.build_spec(
                resources,
                prepared,
                lease=lease,
                permit=permit,
                cancel_registry=cancel_registry,
                token_budget=token_budget,
                mutation_journal=mutation_journal,
            )
            runner = BackgroundRunRunner(event_stream, resources.background_tasks)
            run_id = await runner.start(hub=resources.stream_hub, spec=spec)
        except BaseException:
            try:
                await permit.release()
            finally:
                if lease is not None:
                    await lease.release()
            await release_budget_reservation(
                prepared,
                token_budget,
                getattr(resources, "byok_budget", None),
            )
            raise
        return run_id, spec


__all__ = ["RuntimeLauncher", "RuntimeResources"]
