"""Run finalization primitives shared by synchronous and streaming execution."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage

from ai.orchestrator.runtime.pipeline import RuntimePipeline
from ai.orchestrator.runtime.spec import RunSpec
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.runtime import RuntimePhase

logger = logging.getLogger(__name__)


class RuntimeFinalizer:
    """Own durable run cleanup without knowing the response transport."""

    def __init__(self, pipeline: RuntimePipeline | None = None) -> None:
        self._pipeline = pipeline or RuntimePipeline()

    async def settle_usage(self, spec: RunSpec, usage: RunUsage) -> None:
        """Settle a reserved budget exactly once at the runtime seam."""
        if spec.token_budget is None:
            return
        try:
            if spec.budget_reservation is not None:
                await spec.token_budget.settle(
                    spec.budget_scope or spec.space_id,
                    spec.budget_reservation,
                    usage,
                )
            elif spec.space_id:
                await spec.token_budget.record(spec.budget_scope or spec.space_id, usage)
        except (OSError, RuntimeError, TimeoutError) as exc:
            logger.warning("Token budget record skipped for %s: %s", spec.trace_id, exc)

    async def commit_interrupted_prefix(self, spec: RunSpec, partial: str) -> None:
        """Persist already-generated text when a run is cooperatively cancelled."""
        if not partial or spec.graph.checkpointer is None:
            return
        try:
            await spec.graph.aupdate_state(
                spec.run_config,
                {"messages": [AIMessage(content=partial, additional_kwargs={"interrupted": True})]},
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Failed to commit interrupted prefix for %s: %s", spec.trace_id, exc)

    async def mark_phase(self, spec: RunSpec, phase: RuntimePhase, *, reason: str) -> None:
        """Persist a terminal/control phase when no graph node can do it."""
        await self._pipeline.mark_phase(
            spec.graph,
            spec.run_config,
            phase,
            run_id=spec.trace_id,
            reason=reason,
        )

    async def flush_mutations(self, spec: RunSpec) -> None:
        """Flush the mutation journal before a run result becomes visible."""
        if spec.mutation_journal is not None:
            await spec.mutation_journal.aflush()


__all__ = ["RuntimeFinalizer"]
