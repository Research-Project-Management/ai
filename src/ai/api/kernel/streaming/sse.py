"""Single-source graph event runner and typed SSE serializer."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any, Final

from ai.api.kernel.admission.context import bind_run_context
from ai.api.kernel.admission.errors import classify_upstream_error
from ai.api.kernel.admission.errors import sanitize_error_message as _sanitize_sse_error
from ai.api.kernel.streaming.translator import (
    SseTranslator,
    format_sse,
    serialize_artifacts,
    serialize_citations,
)
from ai.observability.tracing.trace import RunTraceRecorder
from ai.orchestrator.context.history.post_turn import (
    invalidate_corpus_on_mutations,
    schedule_post_turn_compaction,
)
from ai.orchestrator.governance.grounding import release_answer
from ai.orchestrator.runtime import (
    RunSpec,
    RuntimeExecution,
    RuntimeExecutionCancelled,
    RuntimeFinalizer,
    RuntimePipeline,
)
from ai.shared.contracts.run_control import (
    RunUsage,
)
from ai.shared.contracts.workflow.state import reduce_harness_telemetry
from ai.shared.output.response import (
    assemble_error_response,
    compile_response,
    resolve_response_outcome,
)
from ai.shared.resilience.mutations import build_revert_artifact

logger = logging.getLogger(__name__)
runtime_pipeline = RuntimePipeline()
runtime_execution = RuntimeExecution()
runtime_finalizer = RuntimeFinalizer(runtime_pipeline)
# Cancellation is a user-visible control path.  Keep the polling window below
# one token interval for normal streaming providers so a cancel request does
# not wait for an entire response chunk batch.
CANCEL_CHECK_INTERVAL_SECONDS: Final[float] = 0.05


_CONTROL_NODE_OPERATIONS: Final[dict[str, str]] = {
    "initializer": "initialize",
    "classifier": "classify",
    "supervisor": "supervise",
    "answer": "answer",
    "tool_runner": "tool_runner",
    "synthesizer": "synthesize",
    "validator": "validate",
}


def _prompt_metadata(event: Mapping[str, Any]) -> tuple[str, str]:
    data = event.get("data")
    if not isinstance(data, dict):
        return "", ""
    raw_input = data.get("input")
    messages = (
        raw_input
        if isinstance(raw_input, list)
        else (raw_input.get("messages") if isinstance(raw_input, dict) else None)
    )
    if not isinstance(messages, list):
        return "", ""
    for message in messages:
        additional = getattr(message, "additional_kwargs", None)
        if not isinstance(additional, dict) and isinstance(message, dict):
            additional = message.get("additional_kwargs")
        if isinstance(additional, dict) and additional.get("prompt_id"):
            return str(additional["prompt_id"]), str(additional.get("version") or "")
    return "", ""


def _record_graph_span(
    recorder: RunTraceRecorder | None,
    event: Mapping[str, Any],
    starts: dict[str, tuple[str, str, float, str, str]],
) -> None:
    """Record non-sensitive graph lifecycle spans from LangGraph v2 events."""
    if recorder is None:
        return
    event_name = str(event.get("event") or "")
    name = str(event.get("name") or "")
    if name in {"", "LangGraph", "RunnableLambda"}:
        return
    if event_name in {"on_chain_start", "on_chat_model_start", "on_tool_start"}:
        operation = _CONTROL_NODE_OPERATIONS.get(name)
        prompt_id = ""
        prompt_version = ""
        if event_name == "on_chat_model_start":
            operation = "model_call"
            prompt_id, prompt_version = _prompt_metadata(event)
        elif event_name == "on_tool_start":
            operation = "tool_call"
        if operation is not None:
            run_key = str(event.get("run_id") or "")
            if run_key:
                starts[run_key] = (
                    name,
                    operation,
                    time.perf_counter(),
                    prompt_id,
                    prompt_version,
                )
        return
    if event_name not in {"on_chain_end", "on_chain_error", "on_chat_model_end", "on_tool_end"}:
        return
    run_key = str(event.get("run_id") or "")
    started = starts.pop(run_key, None)
    if started is None:
        return
    name, operation, started_at, prompt_id, prompt_version = started
    metadata = event.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    recorder.record_span(
        agent=name,
        round_index=0,
        operation=operation,
        prompt_id=prompt_id,
        prompt_version=prompt_version,
        model_provider=str(metadata.get("ls_provider") or "") if operation == "model_call" else "",
        model_name=str(metadata.get("ls_model_name") or name) if operation == "model_call" else "",
        status="error" if event_name == "on_chain_error" else "ok",
        latency_ms=(time.perf_counter() - started_at) * 1000.0,
    )


async def _handle_cancellation(
    spec: RunSpec,
    translator: SseTranslator,
    finalize_once: Any,
) -> list[tuple[str, dict[str, Any]]]:
    if spec.cancel_registry is not None:
        await spec.cancel_registry.clear(spec.space_id, spec.chat_id)
    frames = list(translator.close_open_block())
    partial = translator.observed_text.strip()
    await runtime_finalizer.commit_interrupted_prefix(spec, partial)
    await runtime_finalizer.mark_phase(spec, "cancelled", reason="cancellation requested by caller")
    final_usage = await finalize_once()
    await runtime_finalizer.flush_mutations(spec)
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
                "runtime_phase": "cancelled",
                "response": compile_response(
                    status="interrupted",
                    content=partial,
                    outcome="interrupted",
                    artifacts=cancel_arts,
                    trace_id=spec.trace_id,
                    usage=final_usage,
                ).model_dump(mode="json"),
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
    runtime_phase: str | None = None
    runtime_event_count = 0
    if spec.graph.checkpointer is not None:
        snapshot = await spec.graph.aget_state(spec.run_config)
        if snapshot.interrupts:
            final_usage = await finalize_once()
            return (
                "hitl.interrupted",
                {
                    "trace_id": spec.trace_id,
                    "chat_id": spec.chat_id,
                    "interrupts": [item.value for item in snapshot.interrupts],
                    "response": compile_response(
                        status="interrupted",
                        content="",
                        outcome="interrupted",
                        trace_id=spec.trace_id,
                        usage=final_usage,
                    ).model_dump(mode="json"),
                },
            )
        values = snapshot.values or {}
        if isinstance(values, dict):
            route = str(values.get("route") or route or "answer")
            citations = serialize_citations(values.get("citations")) or citations
            artifacts = serialize_artifacts(values.get("artifacts")) or artifacts
            if "harness_telemetry" in values:
                telemetry = reduce_harness_telemetry(None, values.get("harness_telemetry"))
            runtime_snapshot = values.get("runtime_snapshot")
            if runtime_snapshot is not None:
                phase = getattr(runtime_snapshot, "phase", None)
                runtime_phase = str(phase) if phase else None
                runtime_event_count = len(values.get("runtime_events") or ())

    final_usage = await finalize_once()
    await runtime_finalizer.flush_mutations(spec)
    await invalidate_corpus_on_mutations(
        spec.cache_redis_client or spec.redis_client,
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
    content, citations, grounded = release_answer(
        required=spec.grounding_required,
        scope=spec.evidence_scope,
        route=route,
        content=translator.observed_text,
        citations=citations,
    )
    if not grounded:
        artifacts = {
            **artifacts,
            "answer_outcome": "insufficient",
            "abstained": True,
        }
    outcome = resolve_response_outcome(status="completed", artifacts=artifacts)
    response = compile_response(
        status="completed",
        content=content,
        route=route,
        outcome=outcome,
        citations=citations,
        artifacts=artifacts,
        trace_id=spec.trace_id,
        usage=final_usage,
    )
    return (
        "run.finished",
        {
            "trace_id": spec.trace_id,
            "route": route,
            "reason": "completed",
            "citations": citations,
            "response": response.model_dump(mode="json"),
            **({"artifacts": artifacts} if artifacts else {}),
            "usage": final_usage.model_dump(),
            "harness_telemetry": telemetry.model_dump(),
            **({"runtime_phase": runtime_phase} if runtime_phase else {}),
            "runtime_event_count": runtime_event_count,
        },
    )


async def iter_graph_events(spec: RunSpec) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield canonical `(event_type, data)` pairs for a LangGraph run and always release lease."""
    started = time.perf_counter()
    last_cancel_check = 0.0
    translator = SseTranslator(
        specialist_names=spec.specialist_names,
        grounding_required=spec.grounding_required,
        evidence_scope=spec.evidence_scope,
    )
    usage_finalized = False
    completed_turn = False
    graph_span_starts: dict[str, tuple[str, str, float, str, str]] = {}

    async def _finalize_once() -> RunUsage:
        nonlocal usage_finalized
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        usage = translator.usage.with_latency(elapsed_ms)
        if usage_finalized:
            return usage
        usage_finalized = True
        await asyncio.shield(runtime_finalizer.settle_usage(spec, usage))
        return usage

    started_payload = {"trace_id": spec.trace_id, "chat_id": spec.chat_id}
    if spec.model_binding is not None:
        started_payload.update(
            {
                "model": spec.model_binding.model,
                "model_source": spec.model_binding.source,
                "model_provider": spec.model_binding.provider,
            }
        )
    yield "run.started", started_payload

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
            async for event in runtime_execution.events(spec):
                _record_graph_span(spec.trace_recorder, event, graph_span_starts)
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
                    # A single LangGraph event can translate into several SSE
                    # frames.  Check between frames as well as between graph
                    # events so cancellation is responsive during token bursts.
                    if spec.cancel_registry is not None and spec.space_id:
                        if await spec.cancel_registry.is_cancelled(spec.space_id, spec.chat_id):
                            for cancel_pair in await _handle_cancellation(
                                spec, translator, _finalize_once
                            ):
                                yield cancel_pair
                            return

            for pair in translator.close_open_block():
                yield pair

            terminal_event = await _emit_completion_or_interrupt(spec, translator, _finalize_once)
            completed_turn = terminal_event[0] == "run.finished"
            yield terminal_event
        except asyncio.CancelledError:
            await runtime_finalizer.mark_phase(spec, "cancelled", reason="asyncio task cancellation")
            await _finalize_once()
            raise
        except RuntimeExecutionCancelled:
            for pair in await _handle_cancellation(spec, translator, _finalize_once):
                yield pair
            return
        except Exception as exc:
            logger.exception("Run %s failed", spec.trace_id)
            await runtime_finalizer.mark_phase(spec, "failed", reason="graph execution raised an exception")
            await _finalize_once()
            is_byok = bool(spec.llm_override is not None and spec.llm_override.is_byok)
            classified = classify_upstream_error(exc, trace_id=spec.trace_id, is_byok=is_byok)
            if classified is not None:
                yield "run.error", classified.to_sse_payload()
            else:
                response = assemble_error_response(
                    code="internal_error",
                    message=_sanitize_sse_error(exc),
                    trace_id=spec.trace_id,
                    retryable=True,
                    action="retry",
                ).model_dump(mode="json")
                yield (
                    "run.error",
                    {
                        "trace_id": spec.trace_id,
                        "code": "internal_error",
                        "message": _sanitize_sse_error(exc),
                        "is_byok": is_byok,
                        "retryable": True,
                        "response": response,
                        "runtime_phase": "failed",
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
                    logger.debug("Skipping final usage update during loop shutdown")


async def stream_graph_events(
    spec: RunSpec | None = None,
    **kwargs: Any,
) -> AsyncIterator[str]:
    """Render `iter_graph_events` as raw SSE frames for stateless runs."""
    active_spec = spec if spec is not None else RunSpec(**kwargs)
    async for ev_type, data in iter_graph_events(active_spec):
        yield format_sse(ev_type, data)
