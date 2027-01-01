"""Specialist invocation boundary: execute one registered worker safely."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol, cast

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp

from ai.orchestrator.pipeline.execution.policy import (
    RetryPolicy,
    task_attempt_key,
    task_idempotency_key,
)
from ai.orchestrator.pipeline.execution.workers.normalize import normalize_agent_output
from ai.shared.contracts.agents.definition import AgentDefinition, AsyncAgentRunnable
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.errors import AgentError, BackendGatewayError
from ai.shared.contracts.interaction import coerce_todo_items
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.llm.output import with_nostream, without_nostream
from ai.shared.resilience.timeout.propagation import remaining_seconds

logger = logging.getLogger(__name__)


class SpecialistNode(Protocol):
    """Callable node wrapper executing one registered specialist agent slice."""

    async def __call__(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]: ...


def make_specialist_node(
    agent_definition: AgentDefinition,
    *,
    has_guards: bool = False,
    retry_policy: RetryPolicy | None = None,
) -> SpecialistNode:
    """Wrap an agent with bounded retry, timeout isolation, and error normalization."""
    active_retry_policy = retry_policy or RetryPolicy(
        max_attempts=agent_definition.retry_max_attempts,
        base_delay_seconds=agent_definition.retry_base_delay_seconds,
    )

    async def _run_specialist(state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        can_stream = not has_guards and bool(state.get("agent_streaming_allowed"))
        base_config = cast(
            dict[str, Any],
            dict(without_nostream(config) if can_stream else with_nostream(config)),
        )
        handler = agent_definition.handler
        active_task_id = str(state.get("active_task_id") or "")
        configurable = dict(base_config.get("configurable") or {})
        run_id = str(base_config.get("run_id") or configurable.get("thread_id") or "workflow")
        logical_task_id = active_task_id or f"{agent_definition.name}-task"
        stable_idempotency_key = task_idempotency_key(run_id, logical_task_id)
        attempt = 1
        while True:
            attempt_config = dict(base_config)
            attempt_config["configurable"] = {
                **configurable,
                "runtime_attempt": attempt,
                "idempotency_key": stable_idempotency_key,
                "runtime_attempt_key": task_attempt_key(run_id, logical_task_id, attempt),
            }
            remaining = remaining_seconds(cast(Any, attempt_config))
            timeout_seconds = agent_definition.timeout_seconds
            if remaining is not None:
                timeout_seconds = min(timeout_seconds, remaining)
            if timeout_seconds <= 0:
                out = AgentResult(
                    agent=agent_definition.name,
                    task_id=active_task_id,
                    content="",
                    status="error",
                    stop_reason="timed_out",
                    error_source="upstream_llm",
                    error="request deadline exhausted before specialist call",
                )
                break
            try:
                coro = (
                    handler.ainvoke(state, config=cast(RunnableConfig, attempt_config))
                    if isinstance(handler, AsyncAgentRunnable)
                    else handler(state, cast(RunnableConfig, attempt_config))
                )
                raw_result = await asyncio.wait_for(coro, timeout=timeout_seconds)
                out = normalize_agent_output(agent_definition.name, raw_result)
            except GraphBubbleUp:
                raise
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                out = AgentResult(
                    agent=agent_definition.name,
                    task_id=active_task_id,
                    content="",
                    status="error",
                    stop_reason="timed_out",
                    error_source="upstream_llm",
                    error=(
                        f"TimeoutError: specialist exceeded {agent_definition.timeout_seconds}s"
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "Specialist '%s' failed: %s", agent_definition.name, exc, exc_info=True
                )
                failure = classify_upstream_failure(exc)
                is_backend_error = isinstance(exc, (httpx.HTTPError, BackendGatewayError))
                source = "backend_api" if is_backend_error else "upstream_llm"
                # A provider rate limit is already a definitive response for this
                # role. The gateway may select an explicitly configured fallback,
                # but the specialist runner must not repeat the same role call and
                # burn the request deadline while the provider window is exhausted.
                retryable = (failure.retryable and not failure.rate_limited) or (
                    isinstance(exc, BackendGatewayError) and exc.status_code is None
                )
                error_detail = AgentError.from_failure(
                    f"{type(exc).__name__}: {exc}",
                    source=source,
                    stop_reason="error",
                ).model_copy(
                    update={
                        "retryable": retryable,
                        "remediation": "retry" if retryable else "inspect",
                    }
                )
                out = AgentResult(
                    agent=agent_definition.name,
                    task_id=active_task_id,
                    content="",
                    status="error",
                    stop_reason="error",
                    error_source=source,
                    error=f"{type(exc).__name__}: {exc}",
                    error_detail=error_detail,
                )

            if out.status != "error" or not active_retry_policy.can_retry(out, attempt=attempt):
                break
            delay = active_retry_policy.delay_seconds(attempt=attempt)
            logger.info(
                "Retrying specialist '%s' attempt %s/%s after %.2fs",
                agent_definition.name,
                attempt + 1,
                active_retry_policy.max_attempts,
                delay,
            )
            remaining = remaining_seconds(cast(Any, attempt_config))
            if remaining is not None and remaining <= delay:
                break
            if delay:
                await asyncio.sleep(delay)
            attempt += 1

        if active_task_id and not out.task_id:
            out = out.model_copy(update={"task_id": active_task_id})
        node_delta: dict[str, Any] = {"agent_outputs": [out], "usage": out.usage}
        raw_todos = out.artifacts.get("todos")
        if isinstance(raw_todos, list) and raw_todos:
            node_delta["todos"] = list(coerce_todo_items(raw_todos))
        return node_delta

    return _run_specialist


__all__ = ["SpecialistNode", "make_specialist_node"]
