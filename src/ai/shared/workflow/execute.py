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

from ai.shared.contracts.hooks import HookContext, ToolHook
from ai.shared.resilience.tool_runner import execute_tool_safely
from ai.shared.workflow.batch import (
    BatchTracker,
    HasProvenance,
    ToolResult,
    dedupe_citations,
    observation_of,
)
from ai.shared.workflow.events import ToolEventPublisher, summarize_tool_input
from ai.shared.workflow.guard import (
    CALL_SIG_KEY,
    call_signature,
    repeat_guard_hook,
)
from ai.shared.workflow.registry import ToolSpec
from ai.shared.workflow.tools import SharedToolSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchOutcome[C: HasProvenance]:
    """Observations and citations after the batch, plus whether the turn can end now."""

    observations: list[dict[str, Any]]
    citations: list[C]
    is_terminal: bool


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
    obs = list(observations)
    cites = list(citations)
    batch = BatchTracker(expected_calls=len(approved))
    active_hooks: tuple[ToolHook, ...] = (repeat_guard_hook(), *hooks)

    async def _run_one(
        spec: ToolSpec,
        args_mapping: Mapping[str, Any],
        call_id: str,
    ) -> R:
        args = spec.args_schema.model_validate(args_mapping)
        await events.emit_tool_started(
            spec.name,
            config,
            call_id=call_id,
            tool_input=summarize_tool_input(args_mapping) or None,
        )
        try:
            if isinstance(spec, SharedToolSpec):
                result = cast(
                    R,
                    await execute_tool_safely(
                        spec.handler,
                        args,
                        config,
                        timeout_seconds=timeout_seconds,
                        max_retries=1 if spec.idempotent else 0,
                        tool_name=spec.name,
                    ),
                )
            else:
                result = await execute_tool_safely(
                    invoke,
                    spec,
                    args,
                    timeout_seconds=timeout_seconds,
                    max_retries=1 if spec.idempotent else 0,
                    tool_name=spec.name,
                )
        except GraphBubbleUp:
            raise
        except gateway_error as exc:
            result = failure(spec.name, str(getattr(exc, "detail", exc)))
        except Exception as exc:
            logger.warning("Tool '%s' failed: %s", spec.name, exc, exc_info=True)
            result = failure(spec.name, f"{type(exc).__name__}: {exc}")
        return result

    async def _record_one(
        spec: ToolSpec, args_mapping: Mapping[str, Any], result: R, call_id: str
    ) -> None:
        nonlocal cites
        batch.observe(risk_tier=spec.risk_tier, status=result.status)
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
        cites = dedupe_citations(cites, list(result.citations))

    idx = 0
    total = len(approved)
    while idx < total:
        call = approved[idx]
        spec = get_spec(str(call.get("tool") or ""))
        if spec is None:
            batch.observe(risk_tier=None, status=None)
            idx += 1
            continue

        if spec.risk_tier == "read":
            read_group: list[tuple[ToolSpec, Mapping[str, Any], str]] = []
            while idx < total:
                next_call = approved[idx]
                next_spec = get_spec(str(next_call.get("tool") or ""))
                if next_spec is None or next_spec.risk_tier != "read":
                    break
                raw_args = next_call.get("args")
                read_group.append(
                    (
                        next_spec,
                        raw_args if isinstance(raw_args, Mapping) else {},
                        f"call_{secrets.token_hex(6)}",
                    )
                )
                idx += 1
            if len(read_group) == 1:
                single_spec, single_args, single_cid = read_group[0]
                await _record_one(
                    single_spec,
                    single_args,
                    await _run_one(single_spec, single_args, single_cid),
                    single_cid,
                )
            else:
                results = await asyncio.gather(
                    *(_run_one(s, a, cid) for s, a, cid in read_group),
                )
                for (g_spec, g_args, g_cid), res in zip(read_group, results, strict=True):
                    await _record_one(g_spec, g_args, res, g_cid)
            continue

        raw_args = call.get("args")
        args_mapping = raw_args if isinstance(raw_args, Mapping) else {}
        write_cid = f"call_{secrets.token_hex(6)}"
        await _record_one(
            spec,
            args_mapping,
            await _run_one(spec, args_mapping, write_cid),
            write_cid,
        )
        idx += 1

    return BatchOutcome(observations=obs, citations=cites, is_terminal=batch.is_terminal)
