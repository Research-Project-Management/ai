"""Runtime pipeline facade for executing and finalizing one graph run."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.orchestrator.runtime.controller import RuntimeController
from ai.shared.contracts.workflow.runtime import RuntimePhase

logger = logging.getLogger(__name__)
runtime_controller = RuntimeController()


class RuntimePipeline:
    """Own the run-level execution seam around the business graph.

    The business graph decides *what* AI work happens. This facade owns the
    run-level concerns that must be identical for sync, streaming, and worker
    callers: deadline enforcement and terminal runtime transitions.
    """

    async def invoke(
        self,
        graph: CompiledStateGraph,
        graph_input: Any,
        config: RunnableConfig,
        *,
        timeout_seconds: float | None = None,
        run_id: str = "",
    ) -> Any:
        """Execute the business graph and mark timeout/failure centrally."""
        try:
            if timeout_seconds is None:
                return await graph.ainvoke(graph_input, config=config)
            async with asyncio.timeout(timeout_seconds):
                return await graph.ainvoke(graph_input, config=config)
        except TimeoutError:
            await self.mark_phase(
                graph,
                config,
                "timed_out",
                run_id=run_id,
                reason="runtime deadline exceeded",
            )
            raise
        except asyncio.CancelledError:
            await self.mark_phase(
                graph,
                config,
                "cancelled",
                run_id=run_id,
                reason="runtime task was cancelled",
            )
            raise
        except BaseException:
            await self.mark_phase(
                graph,
                config,
                "failed",
                run_id=run_id,
                reason="business pipeline raised an exception",
            )
            raise

    async def mark_phase(
        self,
        graph: CompiledStateGraph,
        config: RunnableConfig,
        phase: RuntimePhase,
        *,
        run_id: str = "",
        reason: str,
    ) -> None:
        """Persist one terminal/control phase without exposing graph details to callers."""
        if graph.checkpointer is None:
            return
        try:
            checkpoint = await graph.aget_state(config)
            values = checkpoint.values if isinstance(checkpoint.values, dict) else {}
            configurable = config.get("configurable") or {}
            resolved_run_id = str(
                config.get("run_id")
                or configurable.get("thread_id")
                or run_id
                or "workflow"
            )
            snapshot, event = runtime_controller.advance(
                values.get("runtime_snapshot"),
                run_id=resolved_run_id,
                phase=phase,
                sequence=len(values.get("runtime_events") or ()) + 1,
                round_index=int(values.get("round_count") or 0),
                reason=reason,
            )
            await graph.aupdate_state(
                config,
                {"runtime_snapshot": snapshot, "runtime_events": [event]},
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Failed to persist runtime phase %s: %s", phase, exc)


__all__ = ["RuntimePipeline"]
