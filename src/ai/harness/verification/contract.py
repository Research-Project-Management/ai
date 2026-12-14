"""Closed-loop contract verifier checking plan-execution alignment, todos, and groundedness."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.harness import VerificationVerdict
from ai.shared.contracts.output import DraftOutput


@lru_cache(maxsize=64)
def _compiled_agent_name_pattern(agent_name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9_]){re.escape(agent_name)}(?![a-z0-9_])", re.IGNORECASE)


def evaluate_groundedness_signals(
    draft: DraftOutput,
    state: Mapping[str, Any] | Any,
) -> tuple[bool, bool, int]:
    """Compute `(grounded, low_evidence, incomplete_todos)` consistently for guards and verifier."""
    outputs = draft.agent_outputs
    low_evidence = bool(draft.artifacts.get("low_evidence")) or (
        bool(outputs) and all(bool(out.artifacts.get("low_evidence")) for out in outputs)
    )
    todos = state.get("todos") if isinstance(state, Mapping) else ()
    incomplete_todos = sum(
        1 for item in (todos or ()) if getattr(item, "status", "") != "completed"
    )
    grounded = (not low_evidence) and (bool(draft.citations) or not outputs)
    return grounded, low_evidence, incomplete_todos


def _find_unexecuted_planned_agents(
    plan_summary: str,
    ran_agents: frozenset[str],
    registry: AgentRegistry,
    remaining_stages: Any = (),
) -> tuple[str, ...]:
    """Identify planned specialists (from typed `remaining_stages` or `plan_summary`) not yet executed."""
    if not ran_agents or registry.is_empty:
        return ()

    missing: list[str] = []
    if isinstance(remaining_stages, list | tuple):
        for stage in remaining_stages:
            if not isinstance(stage, list | tuple):
                continue
            for ag in stage:
                name = str(ag or "").strip()
                if name in registry.names and name not in ran_agents and name not in missing:
                    missing.append(name)

    clean_plan = plan_summary.strip()
    if clean_plan:
        for agent_definition in registry.definitions:
            if agent_definition.name in ran_agents or agent_definition.name in missing:
                continue
            if _compiled_agent_name_pattern(agent_definition.name).search(clean_plan):
                missing.append(agent_definition.name)
    return tuple(missing)


def verify_turn_completion(
    draft: DraftOutput,
    state: Mapping[str, Any],
    *,
    registry: AgentRegistry,
    max_rounds: int,
    enabled: bool = True,
) -> VerificationVerdict:
    """Evaluate output groundedness & plan completion; emit bounded replan verdict when incomplete."""
    outputs = draft.agent_outputs
    grounded, low_evidence, incomplete_todos = evaluate_groundedness_signals(draft, state)
    ran_agents = frozenset(out.agent for out in outputs if out.status == "ok")
    plan_summary = str(state.get("plan_summary") or "")
    decision = state.get("routing_decision")
    if not plan_summary and decision is not None:
        plan_summary = str(getattr(decision, "plan_summary", "") or "")

    unexecuted_agents = _find_unexecuted_planned_agents(
        plan_summary,
        ran_agents,
        registry,
        state.get("remaining_stages") or (),
    )

    failure_codes: list[str] = []
    reasons: list[str] = []
    if incomplete_todos > 0:
        failure_codes.append("incomplete_todos")
        reasons.append(f"{incomplete_todos} todo item(s) remain incomplete.")
    if unexecuted_agents:
        failure_codes.append("unexecuted_planned_agent")
        formatted = ", ".join(f"`{name}`" for name in unexecuted_agents)
        reasons.append(
            f"Active plan summary references {formatted}, which has not been executed yet."
        )
    if low_evidence:
        failure_codes.append("low_evidence")
    output_conflicts = draft.artifacts.get("output_conflicts")
    if isinstance(output_conflicts, list | tuple) and output_conflicts:
        failure_codes.append("specialist_output_conflict")
        reasons.append(
            f"{len(output_conflicts)} specialist task conflict(s) require reconciliation."
        )

    verification_meta: dict[str, Any] = {
        "grounded": grounded,
        "low_evidence": low_evidence,
        "incomplete_todos": incomplete_todos,
        "unexecuted_planned_agents": list(unexecuted_agents),
        "failure_codes": list(failure_codes),
        "output_conflicts": output_conflicts if isinstance(output_conflicts, list | tuple) else [],
    }

    current_round = int(state.get("round_count", 1))
    prior_retries = int(state.get("verification_retries", 0))
    can_replan = (
        enabled
        and prior_retries < 1
        and current_round < max_rounds
        and (
            bool(unexecuted_agents)
            or (incomplete_todos > 0 and bool(outputs))
            or bool(output_conflicts)
        )
    )
    if can_replan:
        feedback = (
            " ".join(reasons)
            + " Dispatch the remaining planned specialist step before synthesizing."
        )
        return VerificationVerdict(
            approved=False,
            should_replan=True,
            feedback=feedback,
            failure_codes=tuple(failure_codes),
            metadata=verification_meta,
        )

    return VerificationVerdict(
        approved=not bool(failure_codes),
        should_replan=False,
        feedback=" ".join(reasons),
        failure_codes=tuple(failure_codes),
        metadata=verification_meta,
    )


__all__ = ["evaluate_groundedness_signals", "verify_turn_completion"]
