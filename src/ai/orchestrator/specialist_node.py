"""Specialist worker dispatch, round synchronization, and output normalization."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.shared.contracts.agent_spec import (
    AgentOutput,
    AgentSpec,
    CitationItem,
    RootState,
)
from ai.shared.contracts.errors import BackendGatewayError
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.interaction import coerce_todo_items
from ai.shared.contracts.orchestration import AgentName, AgentRegistry
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.output import extract_text, strip_reasoning, with_nostream

logger = logging.getLogger(__name__)

_PEER_FINDINGS_AGENTS = frozenset(
    {AgentName.EDITOR, AgentName.LIBRARY, AgentName.PROJECT, AgentName.EXPERIMENT}
)


class SpecialistNode(Protocol):
    """Callable node wrapper executing one registered specialist agent slice."""

    async def __call__(self, state: RootState, config: RunnableConfig) -> dict[str, Any]: ...


def _normalize_citations(raw_citations: Any) -> tuple[CitationItem, ...]:
    if not raw_citations:
        return ()
    items: list[CitationItem] = []
    for item in raw_citations:
        if isinstance(item, CitationItem):
            items.append(item)
        elif isinstance(item, dict):
            items.append(CitationItem.model_validate(item))
    return tuple(items)


def normalize_agent_output(agent_name: str, raw: Any) -> AgentOutput:
    """Coerce raw specialist return values (AgentOutput, dict, str) into an immutable `AgentOutput`."""
    if isinstance(raw, AgentOutput):
        cleaned = strip_reasoning(raw.content)
        return raw if cleaned == raw.content else raw.model_copy(update={"content": cleaned})
    if isinstance(raw, str):
        return AgentOutput(agent=agent_name, content=strip_reasoning(raw))
    if isinstance(raw, dict):
        content = raw.get("final_response") or raw.get("content")
        if content is None:
            msgs = raw.get("messages")
            if isinstance(msgs, list) and msgs:
                last_msg = msgs[-1]
                msg_content = (
                    last_msg.get("content", "")
                    if isinstance(last_msg, dict)
                    else getattr(last_msg, "content", "")
                )
                content = extract_text(msg_content)
            else:
                content = ""
        elif not isinstance(content, str):
            content = extract_text(content)

        status = "error" if raw.get("status") == "error" else "ok"
        error = str(raw["error"]) if raw.get("error") is not None else None
        raw_stop = raw.get("stop_reason")
        stop_reason = (
            raw_stop
            if raw_stop
            in {"completed", "timed_out", "cancelled", "max_steps", "interrupted", "error"}
            else ("error" if status == "error" else "completed")
        )
        raw_src = raw.get("error_source")
        error_source = (
            raw_src if raw_src in {"upstream_llm", "backend_api", "tool", "internal"} else None
        )
        raw_usage = raw.get("usage")
        return AgentOutput(
            agent=agent_name,
            task_id=str(raw.get("task_id") or ""),
            content=strip_reasoning(content),
            status=status,
            stop_reason=stop_reason,
            error_source=error_source,
            error=error,
            citations=_normalize_citations(raw.get("citations")),
            artifacts=dict(raw.get("artifacts") or {}),
            usage=raw_usage if isinstance(raw_usage, RunUsage) else RunUsage(),
            is_final=bool(raw.get("is_final", False)),
        )
    return AgentOutput(agent=agent_name, content=str(raw))


def make_specialist_node(
    spec: AgentSpec,
    *,
    has_guards: bool = False,
    max_rounds: int = 4,
) -> SpecialistNode:
    """Wrap an `AgentSpec` handler with timeout isolation, streaming tags, and error normalization."""

    async def _run_specialist(state: RootState, config: RunnableConfig) -> dict[str, Any]:
        decision = state.get("routing_decision")
        current_round = int(state.get("round_count", 1))
        has_future_work = bool(state.get("remaining_stages")) or bool(
            decision is not None and decision.needs_followup
        )
        can_stream = (
            not has_guards
            and not state.get("agent_outputs")
            and decision is not None
            and len(decision.targets) == 1
            and not (has_future_work and current_round < max_rounds)
        )
        call_config = config if can_stream else with_nostream(config)
        handler = spec.handler
        try:
            coro = (
                handler.ainvoke(state, config=call_config)
                if hasattr(handler, "ainvoke")
                else handler(state, call_config)
            )
            raw_result = await asyncio.wait_for(coro, timeout=spec.timeout_seconds)
        except GraphBubbleUp:
            raise
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            # Report specialist timeout orthogonally so the synthesizer/UI can recover cleanly.
            return {
                "agent_outputs": [
                    AgentOutput(
                        agent=spec.name,
                        content="",
                        status="error",
                        stop_reason="timed_out",
                        error_source="upstream_llm",
                        error=f"TimeoutError: specialist exceeded {spec.timeout_seconds}s",
                    )
                ]
            }
        except Exception as exc:
            logger.warning("Specialist '%s' failed: %s", spec.name, exc, exc_info=True)
            exc_name = type(exc).__name__
            source = (
                "backend_api"
                if isinstance(exc, (httpx.HTTPError, BackendGatewayError))
                else "internal"
            )
            return {
                "agent_outputs": [
                    AgentOutput(
                        agent=spec.name,
                        content="",
                        status="error",
                        stop_reason="error",
                        error_source=source,
                        error=f"{exc_name}: {exc}",
                    )
                ]
            }
        out = normalize_agent_output(spec.name, raw_result)
        active_tid = str(state.get("active_task_id") or "")
        if active_tid and not out.task_id:
            out = out.model_copy(update={"task_id": active_tid})
        node_delta: dict[str, Any] = {"agent_outputs": [out], "usage": out.usage}
        raw_todos = out.artifacts.get("todos")
        if isinstance(raw_todos, list) and raw_todos:
            node_delta["todos"] = list(coerce_todo_items(raw_todos))
        return node_delta

    return _run_specialist


class SpecialistNodeRunner:
    """Encapsulates parallel `Send` worker dispatch, Blackboard round synchronization, and replan gating."""

    def __init__(
        self,
        *,
        registry: AgentRegistry,
        harness: MultiAgentHarness,
        max_rounds: int,
        max_turn_tokens: int | None = None,
    ) -> None:
        self._registry = registry
        self._harness = harness
        self._max_rounds = max_rounds
        self._max_turn_tokens = max_turn_tokens

    @staticmethod
    def _latest_round_has_unresolved(state: RootState) -> bool:
        outputs = state.get("agent_outputs") or ()
        if not outputs:
            return False
        executed = state.get("executed_rounds") or ()
        last_spec = executed[-1] if executed else ""
        batch_len = max(1, len([part for part in last_spec.split(",") if part.strip()]))
        return any(bool(o.artifacts.get("unresolved_questions")) for o in outputs[-batch_len:])

    def dispatch(self, state: RootState, profile: HarnessProfile) -> str | list[Send]:
        """Fan out `Send` commands to selected specialist slices, or route to direct/synthesizer."""
        decision = state.get("routing_decision")
        if decision is None or decision.mode != "delegate" or not decision.targets:
            prior_outputs = state.get("agent_outputs") or ()
            if (
                decision is not None
                and decision.mode == "direct"
                and any(bool(o.artifacts.get("unresolved_questions")) for o in prior_outputs)
            ):
                return "direct_respond"
            return "synthesizer" if prior_outputs else "direct_respond"

        entries = state.get("blackboard") or ()
        ledger = state.get("entity_ledger") or ()
        raw_ctx = state.get("context")
        dispatched: list[Send] = []
        for target in decision.targets:
            spec = self._registry.get(target.agent)
            is_air_gapped = bool(spec is not None and spec.air_gapped)
            handoff, _ = self._harness.build_worker_handoff(
                entries,
                target_is_air_gapped=is_air_gapped,
                include_prose=(target.agent not in _PEER_FINDINGS_AGENTS),
                blackboard_enabled=profile.handoff_blackboard,
                airgap_enabled=profile.scope_airgap,
            )
            if not handoff and ledger:
                handoff = self._harness.build_cross_turn_handoff(
                    ledger,
                    target_is_air_gapped=is_air_gapped,
                    blackboard_enabled=profile.handoff_blackboard,
                    airgap_enabled=profile.scope_airgap,
                )
            projected_ctx, _ = self._harness.project_worker_context(
                raw_ctx,
                target_is_air_gapped=is_air_gapped,
                airgap_enabled=profile.scope_airgap,
            )
            slice_state: dict[str, Any] = {
                **state,
                "active_agent": target.agent,
                "active_task_id": target.task_id,
                "active_source_ids": target.source_ids,
                "active_target_urls": target.target_urls,
                "peer_findings_enabled": profile.handoff_blackboard,
                "active_instruction": (
                    f"{target.instruction}\n\n{handoff}" if handoff else target.instruction
                ),
            }
            if is_air_gapped and profile.scope_airgap:
                slice_state["context"] = projected_ctx
                slice_state["agent_outputs"] = [
                    o
                    for o in (state.get("agent_outputs") or ())
                    if (s := self._registry.get(o.agent)) is not None and s.air_gapped
                ]
            dispatched.append(Send(target.agent, slice_state))
        return dispatched

    def round_gate(self, state: RootState, profile: HarnessProfile) -> dict[str, Any]:
        """Record structured Blackboard entries and air-gap telemetry after specialist completion."""
        new_entries = self._harness.record_round_blackboard(
            state.get("agent_outputs") or (),
            existing_entries=state.get("blackboard") or (),
            round_index=int(state.get("round_count", 1)),
            registry=self._registry,
            blackboard_enabled=profile.handoff_blackboard,
        )
        decision = state.get("routing_decision")
        scrubbed_total = 0
        if decision is not None and profile.scope_airgap:
            raw_ctx = state.get("context")
            for target in decision.targets:
                spec = self._registry.get(target.agent)
                if spec is not None and spec.air_gapped:
                    _, scrubbed_cnt = self._harness.project_worker_context(
                        raw_ctx,
                        target_is_air_gapped=True,
                        airgap_enabled=True,
                    )
                    scrubbed_total += scrubbed_cnt

        projected_ids = sum(sum(len(v) for v in e.verified_ids.values()) for e in new_entries)
        updates: dict[str, Any] = {}
        if new_entries:
            updates["blackboard"] = new_entries
        if new_entries or scrubbed_total > 0:
            updates["harness_telemetry"] = HarnessTelemetry(
                blackboard_entries_recorded=len(new_entries),
                blackboard_ids_projected=projected_ids,
                airgap_keys_scrubbed=scrubbed_total,
            )
        return updates

    def route_after_round(self, state: RootState, profile: HarnessProfile) -> str:
        """Continue to next supervisor round on planned stages, escalation, or reactive fallback."""
        decision = state.get("routing_decision")
        current_round = state.get("round_count", 1)
        if current_round >= self._max_rounds:
            return "synthesizer"
        if self._max_turn_tokens is not None:
            usage = state.get("usage")
            if isinstance(usage, RunUsage) and usage.total_tokens >= self._max_turn_tokens:
                return "synthesizer"
        if current_round == 1 and self._latest_round_has_unresolved(state):
            return "supervisor"
        if state.get("remaining_stages"):
            return "supervisor"
        if decision is not None and decision.needs_followup:
            return "supervisor"
        if self._harness.should_replan_after_round(
            prior_outputs=state.get("agent_outputs") or (),
            executed_rounds=state.get("executed_rounds") or (),
            request_context=state.get("context"),
            registry=self._registry,
            airgap_enabled=profile.scope_airgap,
            governor_enabled=profile.execution_governor,
        ):
            return "supervisor"
        return "synthesizer"


__all__ = [
    "SpecialistNode",
    "SpecialistNodeRunner",
    "make_specialist_node",
    "normalize_agent_output",
]
