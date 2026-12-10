"""Single-source graph event runner and typed SSE serializer."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Final

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.api.gate.auth import bind_run_context
from ai.api.gate.errors import classify_upstream_error
from ai.api.gate.errors import sanitize_error_message as _sanitize_sse_error
from ai.api.post_turn import invalidate_corpus_on_mutations, schedule_post_turn_compaction
from ai.api.stream.translator import (
    SseTranslator,
    format_sse,
    serialize_artifacts,
    serialize_citations,
)
from ai.shared.contracts.agent_spec import reduce_harness_telemetry
from ai.shared.contracts.audit import RunAuditStore
from ai.shared.contracts.run_control import (
    RunCancellationRegistry,
    RunUsage,
    ThreadLease,
    ThreadLeaseStore,
)
from ai.shared.contracts.session import ContextCompactor
from ai.shared.llm.override import LLMOverride
from ai.shared.resilience.concurrency import ConcurrencyPermit
from ai.shared.resilience.metrics import ToolExecutionMetrics
from ai.shared.resilience.mutations import JournalStore, build_revert_artifact
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import TokenBudget

logger = logging.getLogger(__name__)
CANCEL_CHECK_INTERVAL_SECONDS: Final[float] = 0.3


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Bundled execution parameters for one LangGraph run (detached or stateless SSE)."""

    graph: CompiledStateGraph
    graph_input: Any
    run_config: RunnableConfig
    specialist_names: frozenset[str]
    trace_id: str
    chat_id: str
    space_id: str = ""
    cancel_registry: RunCancellationRegistry | None = None
    token_budget: TokenBudget | None = None
    llm_override: LLMOverride | None = None
    delegation_token: str = ""
    tool_metrics: ToolExecutionMetrics | None = None
    mutation_journal: JournalStore | None = None
    audit_store: RunAuditStore | None = None
    lease: ThreadLease | None = None
    concurrency_permit: ConcurrencyPermit | None = None
    redis_client: Any | None = None
    compactor: ContextCompactor | None = None
    background_tasks: BackgroundTaskTracker | None = None
    thread_leases: ThreadLeaseStore | None = None
    model_name: str = ""
    stateless: bool = False


async def _commit_interrupted_prefix(spec: RunSpec, partial: str) -> None:
    if not partial or spec.graph.checkpointer is None:
        return
    try:
        await spec.graph.aupdate_state(
            spec.run_config,
            {"messages": [AIMessage(content=partial, additional_kwargs={"interrupted": True})]},
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to commit interrupted prefix for %s: %s", spec.trace_id, exc)


async def _handle_cancellation(
    spec: RunSpec,
    translator: SseTranslator,
    finalize_once: Any,
) -> list[tuple[str, dict[str, Any]]]:
    if spec.cancel_registry is not None:
        await spec.cancel_registry.clear(spec.space_id, spec.chat_id)
    frames = list(translator.close_open_block())
    partial = translator.observed_text.strip()
    await _commit_interrupted_prefix(spec, partial)
    final_usage = await finalize_once()
    if spec.mutation_journal is not None:
        await spec.mutation_journal.aflush()
    revert_art = build_revert_artifact(
        spec.mutation_journal,
        space_id=spec.space_id,
        trace_id=spec.trace_id,
    )
    cancel_arts = {"revertible_turn": revert_art} if revert_art is not None else {}
    frames.append(
        (
            "run.cancelled",
            {
                "trace_id": spec.trace_id,
                "chat_id": spec.chat_id,
                "interrupted": bool(partial),
                **({"artifacts": cancel_arts} if cancel_arts else {}),
                "usage": final_usage.model_dump(),
            },
        )
    )
    return frames


async def _emit_completion_or_interrupt(
    spec: RunSpec,
    translator: SseTranslator,
    finalize_once: Any,
) -> tuple[str, dict[str, Any]]:
    route = translator.observed_route
    citations = translator.observed_citations
    artifacts = translator.observed_artifacts
    telemetry = translator.observed_telemetry
    if spec.graph.checkpointer is not None:
        snapshot = await spec.graph.aget_state(spec.run_config)
        if snapshot.interrupts:
            await finalize_once()
            return (
                "hitl.interrupted",
                {
                    "trace_id": spec.trace_id,
                    "chat_id": spec.chat_id,
                    "interrupts": [item.value for item in snapshot.interrupts],
                },
            )
        values = snapshot.values or {}
        if isinstance(values, dict):
            route = str(values.get("route") or route or "direct")
            citations = serialize_citations(values.get("citations")) or citations
            artifacts = serialize_artifacts(values.get("artifacts")) or artifacts
            if "harness_telemetry" in values:
                telemetry = reduce_harness_telemetry(None, values.get("harness_telemetry"))

    final_usage = await finalize_once()
    if spec.mutation_journal is not None:
        await spec.mutation_journal.aflush()
    await invalidate_corpus_on_mutations(
        spec.redis_client,
        spec.mutation_journal,
        space_id=spec.space_id,
        trace_id=spec.trace_id,
    )
    revert_art = build_revert_artifact(
        spec.mutation_journal,
        space_id=spec.space_id,
        trace_id=spec.trace_id,
        turn_artifacts=artifacts,
    )
    if revert_art is not None:
        artifacts = {**artifacts, "revertible_turn": revert_art}
    return (
        "run.finished",
        {
            "trace_id": spec.trace_id,
            "route": route,
            "reason": "completed",
            "citations": citations,
            **({"artifacts": artifacts} if artifacts else {}),
            "usage": final_usage.model_dump(),
            "harness_telemetry": telemetry.model_dump(),
        },
    )


async def iter_graph_events(spec: RunSpec) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield canonical `(event_type, data)` pairs for a LangGraph run and always release lease."""
    started = time.perf_counter()
    last_cancel_check = 0.0
    translator = SseTranslator(specialist_names=spec.specialist_names)
    usage_finalized = False
    completed_turn = False

    async def _finalize_once() -> RunUsage:
        nonlocal usage_finalized
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        usage = translator.usage.with_latency(elapsed_ms)
        if usage_finalized:
            return usage
        usage_finalized = True
        if spec.token_budget is not None and spec.space_id:
            try:
                await asyncio.shield(spec.token_budget.record(spec.space_id, usage))
            except (OSError, RuntimeError, TimeoutError) as exc:
                logger.warning("Token budget record skipped for %s: %s", spec.trace_id, exc)
        return usage

    yield "run.started", {"trace_id": spec.trace_id, "chat_id": spec.chat_id}

    with bind_run_context(
        delegation_token=spec.delegation_token,
        llm_override=spec.llm_override,
        tool_metrics=spec.tool_metrics,
        mutation_journal=spec.mutation_journal,
        audit_store=spec.audit_store,
        space_id=spec.space_id,
        trace_id=spec.trace_id,
    ):
        try:
            async for event in spec.graph.astream_events(
                spec.graph_input, config=spec.run_config, version="v2"
            ):
                if spec.cancel_registry is not None and spec.space_id:
                    now = time.monotonic()
                    if (now - last_cancel_check) >= CANCEL_CHECK_INTERVAL_SECONDS:
                        last_cancel_check = now
                        if await spec.cancel_registry.is_cancelled(spec.space_id, spec.chat_id):
                            for pair in await _handle_cancellation(
                                spec, translator, _finalize_once
                            ):
                                yield pair
                            return

                for pair in translator.translate_pairs(event):
                    yield pair

            for pair in translator.close_open_block():
                yield pair

            terminal_event = await _emit_completion_or_interrupt(spec, translator, _finalize_once)
            completed_turn = terminal_event[0] == "run.finished"
            yield terminal_event
        except asyncio.CancelledError:
            await _finalize_once()
            raise
        except Exception as exc:
            logger.exception("Run %s failed", spec.trace_id)
            await _finalize_once()
            is_byok = bool(spec.llm_override is not None and spec.llm_override.is_byok)
            classified = classify_upstream_error(exc, trace_id=spec.trace_id, is_byok=is_byok)
            if classified is not None:
                yield "run.error", classified.to_sse_payload()
            else:
                yield (
                    "run.error",
                    {
                        "trace_id": spec.trace_id,
                        "code": "internal_error",
                        "message": _sanitize_sse_error(exc),
                        "is_byok": is_byok,
                        "retryable": True,
                    },
                )
        finally:
            try:
                if spec.concurrency_permit is not None:
                    await spec.concurrency_permit.release()
            finally:
                if spec.lease is not None:
                    await spec.lease.release()
            if completed_turn:
                schedule_post_turn_compaction(
                    tasks=spec.background_tasks,
                    compactor=spec.compactor,
                    graph=spec.graph,
                    run_config=spec.run_config,
                    model_name=spec.model_name,
                    stateless=spec.stateless,
                    thread_leases=spec.thread_leases,
                    space_id=spec.space_id,
                    chat_id=spec.chat_id,
                )
            if not usage_finalized:
                try:
                    await _finalize_once()
                except RuntimeError:
                    # Event loop may already be closing during async generator teardown.
                    return


async def stream_graph_events(
    spec: RunSpec | None = None,
    **kwargs: Any,
) -> AsyncIterator[str]:
    """Render `iter_graph_events` as raw SSE frames for stateless runs."""
    active_spec = spec if spec is not None else RunSpec(**kwargs)
    async for ev_type, data in iter_graph_events(active_spec):
        yield format_sse(ev_type, data)
