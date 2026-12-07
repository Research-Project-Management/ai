"""LLM-backed Supervisor planner and routing decision parser."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.orchestrator.compaction import is_context_overflow_error
from ai.orchestrator.context_policy import SlidingWindowContextPolicy, resolve_turn_budget
from ai.orchestrator.prompts import build_supervisor_prompt
from ai.shared.contracts.agent_spec import AgentTaskAssignment, RootState, RoutingDecision
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.orchestration import AgentRegistry, ContextWindowPolicy
from ai.shared.contracts.run_control import RunUsage
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream


def latest_user_query(messages: Sequence[Any]) -> str:
    """Return the trimmed text of the most recent user message (HumanMessage or dict), or empty string."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            text = extract_text(msg.content).strip()
            if text:
                return text
        elif isinstance(msg, Mapping) and msg.get("role") == "user":
            text = extract_text(msg.get("content", "")).strip()
            if text:
                return text
    return ""


_MAX_PARALLEL_TARGETS = 6


def _parse_str_tuple(raw: Any, *, limit: int = 12) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for elem in raw:
        val = str(elem or "").strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
            if len(out) >= limit:
                break
    return tuple(out)


def parse_routing_decision(
    raw_text: str,
    registry: AgentRegistry,
    *,
    has_prior_outputs: bool = False,
) -> RoutingDecision:
    """Parse and validate Supervisor JSON output against registered specialist agents."""
    fallback_mode = "synthesize" if has_prior_outputs else "direct"
    payload = parse_json_object(raw_text)
    if payload is None:
        return RoutingDecision(mode=fallback_mode, reasoning=f"fallback to {fallback_mode}")

    mode = payload.get("mode")
    raw_tier = str(payload.get("tier") or payload.get("response_tier") or "").strip().lower()
    response_tier: Literal["fast", "standard"] = (
        "fast" if raw_tier == "fast" and not has_prior_outputs else "standard"
    )
    reasoning = str(payload.get("reasoning") or "")
    plan_summary = str(payload.get("plan_summary") or "").strip()
    needs_followup = bool(payload.get("needs_followup", False))
    raw_targets = payload.get("targets")

    if mode == "synthesize":
        return RoutingDecision(
            mode="synthesize" if has_prior_outputs else "direct",
            response_tier="standard" if has_prior_outputs else response_tier,
            reasoning=reasoning or "synthesize",
        )

    if mode != "delegate" or not isinstance(raw_targets, list):
        return RoutingDecision(
            mode=fallback_mode,
            response_tier=response_tier if fallback_mode == "direct" else "standard",
            reasoning=reasoning or fallback_mode,
        )

    seen_slices: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    counts_by_agent: dict[str, int] = {}
    raw_valid: list[tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = []
    for item in raw_targets:
        if not isinstance(item, dict) or len(raw_valid) >= _MAX_PARALLEL_TARGETS:
            continue
        agent_name = str(item.get("agent") or "").strip()
        instruction = str(item.get("instruction") or "").strip()
        if agent_name not in registry.names or not instruction:
            continue
        source_ids = _parse_str_tuple(item.get("source_ids"))
        target_urls = _parse_str_tuple(item.get("target_urls"))
        dedupe_key = (agent_name, " ".join(instruction.lower().split()), source_ids, target_urls)
        if dedupe_key in seen_slices:
            continue
        seen_slices.add(dedupe_key)
        counts_by_agent[agent_name] = counts_by_agent.get(agent_name, 0) + 1
        explicit_tid = str(item.get("task_id") or "").strip()
        raw_valid.append((agent_name, instruction, explicit_tid, source_ids, target_urls))

    if not raw_valid:
        return RoutingDecision(mode=fallback_mode, reasoning=f"fallback to {fallback_mode}")

    seq_by_agent: dict[str, int] = {}
    valid_targets: list[AgentTaskAssignment] = []
    for agent_name, instruction, explicit_tid, source_ids, target_urls in raw_valid:
        seq = seq_by_agent.get(agent_name, 0) + 1
        seq_by_agent[agent_name] = seq
        task_id = explicit_tid or (f"{agent_name}#{seq}" if counts_by_agent[agent_name] > 1 else "")
        valid_targets.append(
            AgentTaskAssignment(
                agent=agent_name,
                instruction=instruction,
                task_id=task_id,
                source_ids=source_ids,
                target_urls=target_urls,
            )
        )

    return RoutingDecision(
        mode="delegate",
        targets=tuple(valid_targets),
        needs_followup=needs_followup,
        plan_summary=plan_summary,
        reasoning=reasoning,
    )


class LLMSupervisorPlanner:
    """Default RoutePlanner using the configured router ChatRunnable."""

    def __init__(
        self,
        router_llm: ChatRunnable,
        *,
        context_policy: ContextWindowPolicy | None = None,
        max_rounds: int = 4,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self._router_llm = router_llm
        self._context_policy: ContextWindowPolicy = context_policy or SlidingWindowContextPolicy(
            max_messages=6, max_chars=12_000
        )
        self._max_rounds = max_rounds
        self._skill_registry = skill_registry or SkillRegistry()

    async def plan(
        self,
        state: RootState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RoutingDecision, RunUsage]:
        messages = state.get("messages", [])
        prior_outputs = state.get("agent_outputs", [])
        latest_human = latest_user_query(messages)

        if not latest_human:
            return (
                RoutingDecision(
                    mode="synthesize" if prior_outputs else "direct",
                    reasoning="empty query",
                ),
                RunUsage(),
            )

        recent = self._context_policy.select_messages(
            messages,
            summary=state.get("session_summary"),
            budget=resolve_turn_budget(state),
        )
        profile = HarnessProfile.from_config(config)
        req_ctx = state.get("context")
        round_count = state.get("round_count", 1)
        skill_catalog, _ = self._skill_registry.render_catalog_if_changed(None)
        system_prompt = build_supervisor_prompt(
            registry.format_catalog(),
            round_count=round_count,
            max_rounds=self._max_rounds,
            plan_summary=state.get("plan_summary", ""),
            prior_outputs=prior_outputs,
            request_context=req_ctx,
            skill_catalog=skill_catalog,
            plan_state=state.get("plan_state"),
            blackboard=state.get("blackboard") or (),
            entity_ledger=state.get("entity_ledger") or (),
            verification_feedback=str(state.get("verification_feedback") or ""),
            blackboard_enabled=profile.handoff_blackboard,
        )

        prompt_messages: list[BaseMessage] = [SystemMessage(content=system_prompt), *recent]
        call_cfg = with_nostream(config)
        try:
            response = await self._router_llm.ainvoke(prompt_messages, config=call_cfg)
        except Exception as exc:
            if not is_context_overflow_error(exc) or len(recent) <= 2:
                raise
            trimmed_prompt: list[BaseMessage] = [
                SystemMessage(content=system_prompt),
                *recent[-2:],
            ]
            response = await self._router_llm.ainvoke(trimmed_prompt, config=call_cfg)
        router_usage = RunUsage.from_message(response)
        raw_text = extract_text(response.content)
        decision = parse_routing_decision(
            raw_text,
            registry,
            has_prior_outputs=bool(prior_outputs),
        )
        return decision, router_usage
