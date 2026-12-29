"""Pure parsing of Supervisor output into the routing contract."""

from __future__ import annotations

from typing import Any, Literal

from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.llm.output import parse_json_object

_MAX_PARALLEL_TARGETS = 6
_MAX_PLANNED_STAGES = 6


def _parse_str_tuple(raw: Any, *, limit: int = 12) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple):
        return ()
    values: list[str] = []
    for elem in raw:
        value = str(elem or "").strip()
        if value and value not in values:
            values.append(value)
        if len(values) >= limit:
            break
    return tuple(values)


def _parse_planned_stages(raw: Any, registry: AgentRegistry) -> tuple[tuple[str, ...], ...]:
    if not isinstance(raw, list | tuple):
        return ()
    stages: list[tuple[str, ...]] = []
    for item in raw[:_MAX_PLANNED_STAGES]:
        candidates = (
            [item]
            if isinstance(item, str)
            else list(item)
            if isinstance(item, (list, tuple))
            else []
        )
        agents = tuple(dict.fromkeys(str(candidate or "").strip() for candidate in candidates))
        valid = tuple(agent for agent in agents if agent in registry.names)
        if valid:
            stages.append(valid)
    return tuple(stages)


def parse_routing_decision(
    raw_text: str,
    registry: AgentRegistry,
    *,
    has_prior_outputs: bool = False,
    has_unresolved_questions: bool = False,
) -> RouteDecision:
    """Parse and validate Supervisor JSON output against registered agents."""
    fallback_mode = "agent" if has_prior_outputs else "answer"
    fallback_status = "blocked" if has_prior_outputs else "ready"
    payload = parse_json_object(raw_text)
    if payload is None:
        return RouteDecision(
            mode=fallback_mode,
            status=fallback_status,
            reasoning=f"fallback to {fallback_mode}",
        )
    mode = payload.get("mode")
    raw_status = str(payload.get("status") or "ready").strip().lower()
    status = "blocked" if raw_status == "blocked" else "ready"
    raw_tier = str(payload.get("tier") or payload.get("response_tier") or "").strip().lower()
    response_tier: Literal["fast", "standard"] = (
        "fast" if raw_tier == "fast" and not has_prior_outputs else "standard"
    )
    reasoning = str(payload.get("reasoning") or "")
    plan_summary = str(payload.get("plan_summary") or "").strip()
    planned_stages = _parse_planned_stages(payload.get("planned_stages"), registry)
    needs_followup = bool(payload.get("needs_followup", False))
    if mode == "answer" and has_unresolved_questions:
        return RouteDecision(
            mode="answer",
            response_tier="standard",
            reasoning=reasoning or "clarify escalated ambiguity",
        )
    if status == "blocked":
        return RouteDecision(
            mode="agent" if has_prior_outputs else "answer",
            status="blocked",
            response_tier=response_tier,
            reasoning=reasoning or "execution blocked",
        )
    raw_targets = payload.get("targets")
    if mode != "agent" or not isinstance(raw_targets, list):
        return RouteDecision(
            mode=fallback_mode,
            status=fallback_status,
            response_tier=response_tier if fallback_mode == "answer" else "standard",
            reasoning=reasoning or fallback_mode,
        )
    seen: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    counts: dict[str, int] = {}
    valid: list[tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = []
    for item in raw_targets[:_MAX_PARALLEL_TARGETS]:
        if not isinstance(item, dict):
            continue
        agent = str(item.get("agent") or "").strip()
        instruction = str(item.get("instruction") or "").strip()
        if agent not in registry.names or not instruction:
            continue
        source_ids = _parse_str_tuple(item.get("source_ids"))
        target_urls = _parse_str_tuple(item.get("target_urls"))
        key = (agent, " ".join(instruction.lower().split()), source_ids, target_urls)
        if key in seen:
            continue
        seen.add(key)
        counts[agent] = counts.get(agent, 0) + 1
        valid.append(
            (agent, instruction, str(item.get("task_id") or "").strip(), source_ids, target_urls)
        )
    if not valid:
        return RouteDecision(
            mode=fallback_mode,
            status=fallback_status,
            reasoning=f"fallback to {fallback_mode}",
        )
    sequence: dict[str, int] = {}
    targets: list[AgentTaskAssignment] = []
    for agent, instruction, explicit_id, source_ids, target_urls in valid:
        sequence[agent] = sequence.get(agent, 0) + 1
        task_id = explicit_id or (f"{agent}#{sequence[agent]}" if counts[agent] > 1 else "")
        targets.append(
            AgentTaskAssignment(
                agent=agent,
                instruction=instruction,
                task_id=task_id,
                source_ids=source_ids,
                target_urls=target_urls,
            )
        )
    dispatched = {target.agent for target in targets}
    future_stage = any(any(agent not in dispatched for agent in stage) for stage in planned_stages)
    return RouteDecision(
        mode="agent",
        status=status,
        targets=tuple(targets),
        needs_followup=needs_followup or future_stage,
        planned_stages=planned_stages,
        plan_summary=plan_summary,
        reasoning=reasoning,
    )


__all__ = ["parse_routing_decision"]
