"""Shared execution of one approved tool batch (the `execute` node body of every tool agent)."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel

from ai.agent_runtime.workflow.batch import (
    BatchTracker,
    HasProvenance,
    ToolResult,
    dedupe_citations,
    observation_of,
)
from ai.agent_runtime.workflow.events import ToolEventPublisher, summarize_tool_input
from ai.agent_runtime.workflow.guard import (
    CALL_SIG_KEY,
    call_signature,
    repeat_guard_hook,
)
from ai.agent_runtime.workflow.registry import ToolSpec
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.hooks import HookContext, ToolHook
from ai.shared.contracts.tools import SharedToolSpec
from ai.shared.resilience.mutations import ensure_turn_mutation_recorded
from ai.shared.resilience.retry.contracts import RetryConfig
from ai.shared.resilience.timeout.propagation import budget_from_config, remaining_seconds
from ai.shared.resilience.tool_runner import execute_tool_safely

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchOutcome[C: HasProvenance]:
    """Observations and citations after the batch, plus whether the turn can end now."""

    observations: list[dict[str, Any]]
    citations: list[C]
    is_terminal: bool


@dataclass(frozen=True, slots=True)
class ToolExecutionRuntime[R: ToolResult]:
    """Cohesive runtime dependencies for executing a batch of approved tool calls."""

    get_spec: Callable[[str], Any]
    invoke: Callable[[Any, BaseModel], Awaitable[R]]
    failure: Callable[[str, str], R]
    gateway_error: type[Exception]
    events: ToolEventPublisher
    timeout_seconds: float


_PreparedCall = tuple[ToolSpec, Mapping[str, Any], str]


def _resolve_call_risk_tier(spec: Any, args_mapping: Mapping[str, Any]) -> str:
    resolver = getattr(spec, "effective_risk_tier", None)
    if callable(resolver):
        return str(resolver(args_mapping))
    return str(spec.risk_tier)


def _group_approved_calls(
    approved: Sequence[Mapping[str, Any]],
    get_spec: Callable[[str], Any],
) -> list[list[_PreparedCall] | None]:
    """Group consecutive read calls for parallel execution while preserving write order."""
    groups: list[list[_PreparedCall] | None] = []
    pending_reads: list[_PreparedCall] = []

    def _flush_reads() -> None:
        if pending_reads:
            groups.append(list(pending_reads))
            pending_reads.clear()

    for call in approved:
        spec = get_spec(str(call.get("tool") or ""))
        if spec is None:
            _flush_reads()
            groups.append(None)
            continue
        raw_args = call.get("args")
        args_mapping: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
        prepared: _PreparedCall = (spec, args_mapping, f"call_{secrets.token_hex(6)}")
        if _resolve_call_risk_tier(spec, args_mapping) == "read":
            pending_reads.append(prepared)
        else:
            _flush_reads()
            groups.append([prepared])

    _flush_reads()
    return groups


async def _invoke_spec[R: ToolResult](
    runtime: ToolExecutionRuntime[R],
    spec: ToolSpec,
    args: BaseModel,
    config: RunnableConfig,
) -> R:
    max_retries = 1 if spec.idempotent else 0
    retry_config = RetryConfig(max_attempts=max_retries + 1)
    remaining = remaining_seconds(config)
    total_timeout_seconds = retry_config.worst_case_seconds(
        attempt_timeout_seconds=runtime.timeout_seconds
    )
    if remaining is not None:
        total_timeout_seconds = min(total_timeout_seconds, remaining)
    if isinstance(spec, SharedToolSpec):
        return cast(
            R,
            await execute_tool_safely(
                spec.handler,
                args,
                config,
                timeout_seconds=runtime.timeout_seconds,
                total_timeout_seconds=total_timeout_seconds,
                max_retries=max_retries,
                tool_name=spec.name,
                budget=budget_from_config(config),
            ),
        )
    return await execute_tool_safely(
        runtime.invoke,
        spec,
        args,
        timeout_seconds=runtime.timeout_seconds,
        total_timeout_seconds=total_timeout_seconds,
        max_retries=max_retries,
        tool_name=spec.name,
        budget=budget_from_config(config),
    )


async def _execute_single_call[R: ToolResult](
    runtime: ToolExecutionRuntime[R],
    spec: ToolSpec,
    args_mapping: Mapping[str, Any],
    call_id: str,
    config: RunnableConfig,
) -> R:
    try:
        args = spec.args_schema.model_validate(args_mapping)
        await runtime.events.emit_tool_started(
            spec.name,
            config,
            call_id=call_id,
            tool_input=summarize_tool_input(args_mapping) or None,
        )
        return await _invoke_spec(runtime, spec, args, config)
    except GraphBubbleUp:
        raise
    except runtime.gateway_error as exc:
        # Isolate gateway errors per tool call so one failure never aborts the batch.
        return runtime.failure(spec.name, str(getattr(exc, "detail", exc)))
    except Exception as exc:
        logger.warning("Tool '%s' failed: %s", spec.name, exc, exc_info=True)
        return runtime.failure(spec.name, f"{type(exc).__name__}: {exc}")


async def _record_call_outcome[C: HasProvenance](
    spec: ToolSpec,
    args_mapping: Mapping[str, Any],
    result: ToolResult,
    call_id: str,
    *,
    batch: BatchTracker,
    active_hooks: tuple[ToolHook, ...],
    obs: list[dict[str, Any]],
    cites: list[C],
    events: ToolEventPublisher,
    config: RunnableConfig,
) -> list[C]:
    batch.observe(
        risk_tier=_resolve_call_risk_tier(spec, args_mapping),
        status=result.status,
    )
    risk_tier = _resolve_call_risk_tier(spec, args_mapping)
    if result.status == "ok" and risk_tier in {"write", "destructive", "safe_write"}:
        ensure_turn_mutation_recorded(
            tool=spec.name,
            agent="",
            entity_id=call_id,
            label=spec.name,
        )
    current_obs = observation_of(result)
    current_obs[CALL_SIG_KEY] = call_signature(spec.name, args_mapping)
    advisory: str | None = None
    spilled_payload: dict[str, Any] | None = None

    for hook in active_hooks:
        patch = await hook(
            HookContext(
                tool=spec.name,
                args=args_mapping,
                result=result,
                observation=current_obs,
                prior_observations=obs,
                config=config,
            )
        )
        if patch is None:
            continue
        if patch.observation is not None:
            current_obs = patch.observation
        if patch.advisory is not None:
            advisory = patch.advisory
        if patch.spilled is not None:
            spilled_payload = patch.spilled.model_dump()

    await events.emit_tool_completed(
        spec.name,
        result.status,
        config,
        call_id=call_id,
        error=result.error,
        spilled=spilled_payload,
        advisory=advisory,
    )
    obs.append(current_obs)
    return dedupe_citations(cites, list(result.citations))


async def run_tool_batch[R: ToolResult, C: HasProvenance](
    *,
    approved: Sequence[Mapping[str, Any]],
    get_spec: Callable[[str], Any],
    invoke: Callable[[Any, BaseModel], Awaitable[R]],
    failure: Callable[[str, str], R],
    gateway_error: type[Exception],
    events: ToolEventPublisher,
    config: RunnableConfig,
    timeout_seconds: float,
    observations: Sequence[dict[str, Any]],
    citations: Sequence[C],
    hooks: Sequence[ToolHook] = (),
) -> BatchOutcome[C]:
    """Run approved calls in order with timeout/retry, failure isolation, and post-execute hooks.

    `invoke(spec, args)` performs the agent-specific call. Failures become `failure(tool, msg)`
    results so one bad tool never aborts the batch; `GraphBubbleUp` (HITL) always propagates.
    """
    runtime = ToolExecutionRuntime(
        get_spec=get_spec,
        invoke=invoke,
        failure=failure,
        gateway_error=gateway_error,
        events=events,
        timeout_seconds=timeout_seconds,
    )
    obs = list(observations)
    cites = list(citations)
    batch = BatchTracker(expected_calls=len(approved))
    profile = HarnessProfile.from_config(config)
    active_hooks: tuple[ToolHook, ...] = (
        (repeat_guard_hook(), *hooks) if profile.execution_governor else tuple(hooks)
    )

    for group in _group_approved_calls(approved, runtime.get_spec):
        if group is None:
            batch.observe(risk_tier=None, status=None)
            continue
        if len(group) == 1:
            spec, args_mapping, cid = group[0]
            results = [await _execute_single_call(runtime, spec, args_mapping, cid, config)]
        else:
            results = list(
                await asyncio.gather(
                    *(
                        _execute_single_call(runtime, spec, args_mapping, cid, config)
                        for spec, args_mapping, cid in group
                    )
                )
            )
        for (spec, args_mapping, cid), res in zip(group, results, strict=True):
            cites = await _record_call_outcome(
                spec,
                args_mapping,
                res,
                cid,
                batch=batch,
                active_hooks=active_hooks,
                obs=obs,
                cites=cites,
                events=runtime.events,
                config=config,
            )

    return BatchOutcome(observations=obs, citations=cites, is_terminal=batch.is_terminal)
