"""Node container encapsulating Supervisor, Synthesizer, Direct, and Guard nodes."""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore
from langgraph.types import Send

from ai.orchestrator.compaction import NullCompactor
from ai.orchestrator.context_policy import resolve_turn_budget
from ai.orchestrator.contracts import (
    AgentRegistry,
    AgentTaskAssignment,
    ContextCompactor,
    ContextWindowPolicy,
    DraftOutput,
    OutputGuard,
    RoutePlanner,
    RoutingDecision,
    SessionSummary,
)
from ai.orchestrator.direct_tools import (
    MAX_DIRECT_TOOL_ROUNDS,
    build_direct_tools,
    execute_direct_tool_calls,
    resolve_space_id,
)
from ai.orchestrator.handoff import build_structured_handoff
from ai.orchestrator.invoker import OverflowResilientInvoker
from ai.orchestrator.planner import latest_user_query
from ai.orchestrator.policies import (
    DEFAULT_POLICIES,
    PolicyChain,
    PolicyContext,
    should_fallback_rag_to_web,
)
from ai.orchestrator.prompts import (
    build_direct_system_prompt,
    build_fast_direct_system_prompt,
    prepare_synthesis_bundle,
)
from ai.shared.citations import select_indexed_citations
from ai.shared.contracts.agent_spec import RESET_AGENT_OUTPUTS, RESET_RUN_USAGE, RootState
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.run_control import RunUsage
from ai.shared.extensions.mcp import McpWorkspaceRegistry
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, with_nostream
from ai.shared.persistence.memory import StoreSpaceMemory, memory_to_prompt_dict

logger = logging.getLogger(__name__)

_MAX_TOOL_CACHE_ENTRIES = 64


@dataclass(frozen=True)
class OrchestratorExtensions:
    """Optional runtime extensions shared across root orchestrator nodes."""

    store: BaseStore | None = None
    skill_registry: SkillRegistry = field(default_factory=SkillRegistry)
    preset_registry: PresetRegistry = field(default_factory=PresetRegistry)
    mcp_registry: McpWorkspaceRegistry = field(default_factory=McpWorkspaceRegistry)
    http_client: httpx.AsyncClient | None = None


def _attach_turn_images(state: RootState) -> RootState:
    """Return a shallow state copy with multimodal `image_url` blocks attached to the latest HumanMessage."""
    raw_ctx = state.get("context")
    if not isinstance(raw_ctx, dict):
        return state
    raw_images = raw_ctx.get("images")
    if not isinstance(raw_images, list) or not raw_images:
        return state
    valid_urls = [
        str(item.get("data_url") or "").strip()
        for item in raw_images
        if isinstance(item, dict) and str(item.get("data_url") or "").strip()
    ]
    if not valid_urls:
        return state
    messages = list(state.get("messages") or ())
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, HumanMessage):
            if isinstance(msg.content, list):
                return state
            text = extract_text(msg.content).strip()
            blocks: list[str | dict[str, Any]] = []
            if text:
                blocks.append({"type": "text", "text": text})
            for url in valid_urls[:4]:
                blocks.append({"type": "image_url", "image_url": {"url": url}})
            messages[idx] = HumanMessage(content=blocks)
            return {**state, "messages": messages}
    return state


def has_blocking_output_guards(output_guards: Sequence[OutputGuard]) -> bool:
    """Return True when any configured output guard does not support live token streaming."""
    return any(
        not bool(getattr(guard, "supports_live_streaming", False)) for guard in output_guards
    )


class RootGraphNodes:
    """Testable DI node suite wired by `build_root_graph`."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        fast_llm: ChatRunnable | None = None,
        registry: AgentRegistry,
        planner: RoutePlanner,
        context_policy: ContextWindowPolicy,
        output_guards: Sequence[OutputGuard],
        max_rounds: int,
        has_blocking_guards: bool | None = None,
        policies: PolicyChain = DEFAULT_POLICIES,
        compactor: ContextCompactor | None = None,
        extensions: OrchestratorExtensions | None = None,
        store: BaseStore | None = None,
        skill_registry: SkillRegistry | None = None,
        preset_registry: PresetRegistry | None = None,
        mcp_registry: McpWorkspaceRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._planner = planner
        self._context_policy = context_policy
        self._output_guards = tuple(output_guards)
        self._has_blocking_guards = (
            has_blocking_guards
            if has_blocking_guards is not None
            else has_blocking_output_guards(self._output_guards)
        )
        self._max_rounds = max_rounds
        self._policies = policies
        self._compactor: ContextCompactor = compactor or NullCompactor()
        self._invoker = OverflowResilientInvoker(
            llm=llm,
            context_policy=context_policy,
            compactor=self._compactor,
        )
        self._fast_invoker = (
            OverflowResilientInvoker(
                llm=fast_llm,
                context_policy=context_policy,
                compactor=self._compactor,
            )
            if fast_llm is not None
            else self._invoker
        )
        ext = extensions or OrchestratorExtensions()
        self._store = store if store is not None else ext.store
        self._skill_registry = skill_registry if skill_registry is not None else ext.skill_registry
        self._preset_registry = (
            preset_registry if preset_registry is not None else ext.preset_registry
        )
        self._mcp_registry = mcp_registry if mcp_registry is not None else ext.mcp_registry
        self._http_client = http_client if http_client is not None else ext.http_client
        self._direct_tools_cache: OrderedDict[tuple[str, str, bool], list[BaseTool]] = OrderedDict()

    @property
    def has_blocking_guards(self) -> bool:
        return self._has_blocking_guards

    def _get_direct_tools(self, state: RootState, config: RunnableConfig) -> list[BaseTool]:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "")
        space_id = resolve_space_id(state, config)
        plan_state = state.get("plan_state")
        plan_entered = bool(plan_state is not None and plan_state.entered)
        cache_key = (thread_id, space_id, plan_entered)
        cached = self._direct_tools_cache.get(cache_key)
        if cached is not None:
            self._direct_tools_cache.move_to_end(cache_key)
            return cached
        tools = build_direct_tools(
            state=state,
            config=config,
            store=self._store,
            skill_registry=self._skill_registry,
            mcp_registry=self._mcp_registry,
            http_client=self._http_client,
        )
        while len(self._direct_tools_cache) >= _MAX_TOOL_CACHE_ENTRIES:
            self._direct_tools_cache.popitem(last=False)
        self._direct_tools_cache[cache_key] = tools
        return tools

    async def turn_init(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Reset transient turn accumulators and optionally enrich workspace preferences."""
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        for key in [k for k in self._direct_tools_cache if k[0] == thread_id]:
            del self._direct_tools_cache[key]

        updates: dict[str, Any] = {
            "agent_outputs": RESET_AGENT_OUTPUTS,
            "citations": [],
            "artifacts": {},
            "usage": RESET_RUN_USAGE,
            "final_response": "",
            "round_count": 0,
            "plan_summary": "",
            "executed_rounds": [],
            "todos": [],
            "direct_tool_round": 0,
            "direct_tool_messages": [],
        }
        raw_req_ctx = state.get("context") or {}
        if isinstance(raw_req_ctx, dict) and isinstance(raw_req_ctx.get("plan_mode"), bool):
            prev_plan = state.get("plan_state") or PlanState()
            updates["plan_state"] = prev_plan.with_active(bool(raw_req_ctx["plan_mode"]))
        if self._store is not None:
            raw_ctx = dict(state.get("context") or {})
            space_id = resolve_space_id(state, config)
            if space_id and "workspace_memory" not in raw_ctx:
                try:
                    entries = await StoreSpaceMemory(self._store).list(space_id, limit=12)
                    if entries:
                        raw_ctx["workspace_memory"] = memory_to_prompt_dict(entries)
                        updates["context"] = raw_ctx
                except Exception as exc:  # noqa: BLE001 - fail-open memory enrichment
                    logger.debug("Long-term store preference lookup skipped: %s", exc)

        messages = state.get("messages") or ()
        if messages:
            next_summary = await self._compactor.compact(
                messages,
                existing=state.get("session_summary"),
                config=config,
                budget=resolve_turn_budget(state),
            )
            if next_summary is not None:
                updates["session_summary"] = next_summary
        return updates

    async def supervisor(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Plan round routing via intent hint or Supervisor `RoutePlanner`."""
        current_round = state.get("round_count", 0) + 1
        hint = (state.get("intent_hint") or "").strip()
        latest_query = latest_user_query(state.get("messages", []))
        router_usage = RunUsage()

        if current_round == 1 and hint == "direct":
            decision = RoutingDecision(
                mode="direct",
                reasoning="explicit direct intent_hint",
            )
        elif current_round == 1 and hint and hint in self._registry.names:
            instruction = latest_query or hint
            decision = RoutingDecision(
                mode="delegate",
                targets=(AgentTaskAssignment(agent=hint, instruction=instruction),),
                needs_followup=False,
                reasoning=f"explicit intent_hint={hint}",
            )
        elif current_round == 1 and self._registry.is_empty:
            decision = RoutingDecision(
                mode="direct",
                reasoning="no specialist agents registered",
            )
        else:
            planner_state = {**state, "round_count": current_round}
            decision, router_usage = await self._planner.plan(
                planner_state,
                self._registry,
                config,
            )

        decision = self._policies.apply(
            decision,
            PolicyContext(
                query=latest_query,
                request_context=state.get("context"),
                prior_outputs=state.get("agent_outputs", []),
                registry=self._registry,
                intent_hint=hint or None,
                has_delegation_token=bool(get_delegation_token()),
            ),
        )

        prev_rounds = list(state.get("executed_rounds") or [])
        if decision.mode == "delegate" and decision.targets:
            prev_rounds.append(",".join(t.agent for t in decision.targets))
        route = "->".join(prev_rounds) if prev_rounds else "direct"
        plan_summary = decision.plan_summary or state.get("plan_summary", "")

        updates: dict[str, Any] = {
            "round_count": current_round,
            "routing_decision": decision,
            "plan_summary": plan_summary,
            "executed_rounds": prev_rounds,
            "route": route,
        }
        if (
            router_usage.total_tokens > 0
            or router_usage.input_tokens > 0
            or router_usage.output_tokens > 0
        ):
            updates["usage"] = router_usage
        return updates

    def dispatch_from_supervisor(self, state: RootState) -> str | list[Send]:
        """Fan out Send commands to selected specialists, or route to direct/synthesizer."""
        decision = state.get("routing_decision")
        if decision is None or decision.mode != "delegate" or not decision.targets:
            return "synthesizer" if state.get("agent_outputs") else "direct_respond"
        handoff = build_structured_handoff(state.get("agent_outputs") or ())
        return [
            Send(
                target.agent,
                {
                    **state,
                    "active_agent": target.agent,
                    "active_instruction": (
                        f"{target.instruction}\n\n{handoff}" if handoff else target.instruction
                    ),
                },
            )
            for target in decision.targets
        ]

    async def round_gate(self, state: RootState) -> dict[str, Any]:
        """Synchronization barrier after parallel specialist execution."""
        del state
        return {}

    def route_after_round(self, state: RootState) -> str:
        """Continue to next supervisor round when follow-up or CRAG web fallback is needed."""
        decision = state.get("routing_decision")
        current_round = state.get("round_count", 1)
        if current_round >= self._max_rounds:
            return "synthesizer"
        if decision is not None and decision.needs_followup:
            return "supervisor"
        agent_outputs = state.get("agent_outputs") or []
        if should_fallback_rag_to_web(agent_outputs, state.get("context"), self._registry):
            return "supervisor"
        return "synthesizer"

    @staticmethod
    def _should_use_fast_direct(
        state: RootState,
        *,
        current_round: int,
        prior_tool_msgs: Sequence[Any],
    ) -> bool:
        """Use the low-latency tool-free direct path only for safe fast-tier turns."""
        decision = state.get("routing_decision")
        if (
            decision is None
            or decision.mode != "direct"
            or decision.response_tier != "fast"
            or current_round > 0
            or prior_tool_msgs
        ):
            return False
        plan_state = state.get("plan_state")
        if plan_state is not None and (plan_state.active or plan_state.entered):
            return False
        raw_ctx = state.get("context")
        if isinstance(raw_ctx, dict) and raw_ctx.get("images"):
            return False
        return not (isinstance(raw_ctx, dict) and bool(str(raw_ctx.get("preset_id") or "").strip()))

    async def direct_respond(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Generate a direct chat answer (or emit pending tool calls for `direct_tools`)."""
        call_cfg = with_nostream(config) if self._has_blocking_guards else config
        current_round = int(state.get("direct_tool_round") or 0)
        prior_tool_msgs = list(state.get("direct_tool_messages") or ())
        if self._should_use_fast_direct(
            state,
            current_round=current_round,
            prior_tool_msgs=prior_tool_msgs,
        ):
            response, usage, forced_summary = await self._fast_invoker.invoke(
                state=state,
                config=config,
                system_prompt=build_fast_direct_system_prompt(state.get("context")),
                call_cfg=call_cfg,
                budget=resolve_turn_budget(state),
                tools=(),
                extra_messages=(),
            )
            updates: dict[str, Any] = {
                "final_response": extract_text(response.content),
                "direct_tool_messages": [],
                "route": "direct",
                "usage": usage,
            }
            if forced_summary is not None:
                updates["session_summary"] = forced_summary
            return updates

        skill_catalog, _ = self._skill_registry.render_catalog_if_changed(None)
        direct_tools = (
            self._get_direct_tools(state, config)
            if current_round < MAX_DIRECT_TOOL_ROUNDS
            else []
        )
        response, usage, forced_summary = await self._invoker.invoke(
            state=_attach_turn_images(state),
            config=config,
            system_prompt=build_direct_system_prompt(
                state.get("context"),
                plan_state=state.get("plan_state"),
                skill_catalog=skill_catalog,
                preset_registry=self._preset_registry,
            ),
            call_cfg=call_cfg,
            budget=resolve_turn_budget(state),
            tools=direct_tools,
            extra_messages=prior_tool_msgs,
        )
        pending_calls = getattr(response, "tool_calls", None) or []
        if pending_calls and current_round < MAX_DIRECT_TOOL_ROUNDS:
            updates = {
                "direct_tool_messages": [*prior_tool_msgs, response],
                "direct_tool_round": current_round + 1,
                "route": "direct",
                "usage": usage,
            }
        else:
            updates = {
                "final_response": extract_text(response.content),
                "direct_tool_messages": [],
                "route": "direct",
                "usage": usage,
            }
        if forced_summary is not None:
            updates["session_summary"] = forced_summary
        return updates

    def route_after_direct(self, state: RootState) -> str:
        """Route to `direct_tools` when `direct_respond` emitted pending tool calls."""
        tool_msgs = state.get("direct_tool_messages") or ()
        if tool_msgs and isinstance(tool_msgs[-1], AIMessage) and tool_msgs[-1].tool_calls:
            return "direct_tools"
        return "output_guard"

    async def direct_tools(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Execute direct tool calls in an isolated node so `interrupt()` never replays the LLM."""
        prior_tool_msgs = list(state.get("direct_tool_messages") or ())
        if not prior_tool_msgs or not isinstance(prior_tool_msgs[-1], AIMessage):
            return {}
        tool_calls = list(prior_tool_msgs[-1].tool_calls or ())
        if not tool_calls:
            return {}

        tools = self._get_direct_tools(state, config)
        outcome = await execute_direct_tool_calls(
            tool_calls=tool_calls,
            tools=tools,
            config=config,
            current_plan_state=state.get("plan_state"),
        )
        updates: dict[str, Any] = {
            "direct_tool_messages": [*prior_tool_msgs, *outcome.tool_messages],
        }
        if outcome.todos is not None:
            updates["todos"] = outcome.todos
        if outcome.plan_state is not None:
            updates["plan_state"] = outcome.plan_state
        return updates

    async def synthesizer(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Aggregate specialist outputs and synthesize the final cited response."""
        outputs = state.get("agent_outputs", [])
        merged_artifacts: dict[str, Any] = {
            key: value for out in outputs for key, value in out.artifacts.items()
        }

        turn_usage = RunUsage()
        forced_summary: SessionSummary | None = None
        if len(outputs) == 1 and outputs[0].is_final and outputs[0].status == "ok":
            content = outputs[0].content
            merged_citations = list(outputs[0].citations)
        else:
            synth_prompt, merged_citations = prepare_synthesis_bundle(outputs)
            call_cfg = with_nostream(config) if self._has_blocking_guards else config
            response, turn_usage, forced_summary = await self._invoker.invoke(
                state=state,
                config=config,
                system_prompt=synth_prompt,
                call_cfg=call_cfg,
                budget=resolve_turn_budget(state),
            )
            content = extract_text(response.content)
            merged_citations = select_indexed_citations(
                content,
                merged_citations,
                allow_legacy_fallback=False,
            )

        updates: dict[str, Any] = {
            "final_response": content,
            "citations": merged_citations,
            "artifacts": merged_artifacts,
            "usage": turn_usage,
        }
        if forced_summary is not None:
            updates["session_summary"] = forced_summary
        return updates

    async def output_guard(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Run sequential `OutputGuard` validators over draft text, citations, and artifacts."""
        draft = DraftOutput(
            content=state.get("final_response", ""),
            citations=tuple(state.get("citations") or ()),
            artifacts=dict(state.get("artifacts") or {}),
            agent_outputs=tuple(state.get("agent_outputs") or ()),
        )
        for guard in self._output_guards:
            draft = await guard.validate(draft, state, config)

        return {
            "messages": [AIMessage(content=draft.content)],
            "final_response": draft.content,
            "citations": list(draft.citations),
            "artifacts": dict(draft.artifacts),
        }


__all__ = [
    "OrchestratorExtensions",
    "RootGraphNodes",
    "has_blocking_output_guards",
]
