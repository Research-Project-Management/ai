
"""Supervisor node prompt builder."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ai.orchestrator.context.ownership import render_ownership_policy
from ai.orchestrator.governance.policies.supervisor import SUPERVISOR_POLICY_RULES
from ai.orchestrator.prompting.sections import render_request_context
from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.classification import ClassificationContext, ClassificationResult
from ai.shared.contracts.routing.delegation import DelegationRequest
from ai.shared.prompting.composer import PromptComposer, versioned_text
from ai.shared.prompting.primitives import build_json_system_prompt
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY


def _current_utc_date() -> str:
    return datetime.now(UTC).date().isoformat()

_SUPERVISOR_ROLE = (
    "You are the central Supervisor orchestrator. Analyze the user's request, active request "
    "context, recent conversation, and completed specialist outputs, then decide the next step."
)
_SUPERVISOR_SCHEMA = (
    '{"mode": "answer" | "agent", '
    '"status": "ready" | "blocked", '
    '"tier": "fast" | "standard", '
    '"targets": [{"agent": "<agent_name>", "instruction": "<self-contained task>", '
    '"source_ids": ["<optional_doc_id>"], "target_urls": ["<optional_url>"]}], '
    '"needs_followup": false, '
    '"planned_stages": [["<stage1_agent>"], ["<stage2_agent>"]], '
    '"plan_summary": "<concise multi-step plan if needs_followup is true>", '
    '"reasoning": "<brief reason>"}'
)


def build_supervisor_prompt(
    catalog: str,
    *,
    round_count: int = 1,
    max_rounds: int = 3,
    plan_summary: str = "",
    remaining_stages: Sequence[Sequence[str]] = (),
    prior_outputs: Sequence[AgentResult] = (),
    request_context: Mapping[str, Any] | None = None,
    skill_catalog: str = "",
    blackboard: Sequence[BlackboardEntry] = (),
    entity_ledger: Sequence[Mapping[str, Any]] = (),
    verification_feedback: str = "",
    blackboard_enabled: bool = True,
    classification_result: ClassificationResult | None = None,
    classification_context: ClassificationContext | None = None,
    handoff_requests: Sequence[DelegationRequest] = (),
) -> str:
    """Build the Supervisor prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    static_sections = [f"## Registered Specialist Agents\n{catalog}"]
    if skill_catalog.strip():
        # Semi-static skill catalog precedes all per-turn volatile context for KV-cache reuse.
        static_sections.append(skill_catalog.strip())

    volatile_parts: list[str] = []
    if classification_result is not None:
        task = classification_result.task
        execution = classification_result.constraints
        topology_label = {
            "sequence": "sequential",
        }.get(execution.topology, execution.topology)
        volatile_parts.append(
            "## Input Classification\n"
            f"Intent: {task.intent}\n"
            f"Domains: {', '.join(task.domains) or 'none'}\n"
            f"Capabilities: {', '.join(task.capabilities) or 'none'}\n"
            f"Disposition: {execution.disposition}\n"
            f"Topology: {topology_label}\n"
            f"Complexity: {execution.complexity}\n"
            f"Risk: {execution.risk_level}\n"
            f"Requires Evidence: {execution.requires_evidence}\n"
            f"Requires Approval: {execution.requires_approval}\n"
            f"OOS Status: {task.oos_status}\n"
            f"Missing Slots: {', '.join(task.missing_slots) or 'none'}\n"
            f"Confidence: {task.confidence:.2f}"
        )
        if classification_context is not None:
            volatile_parts.append(
                "## Classification Context\n"
                + json.dumps(
                    classification_context.prompt_payload(max_chars=4_000),
                    ensure_ascii=False,
                )
            )
    context_block = render_request_context(request_context).strip()
    if context_block:
        volatile_parts.append(context_block)
    policy_block = render_ownership_policy(request_context).strip()
    if policy_block:
        volatile_parts.append(policy_block)

    if blackboard_enabled and entity_ledger and not prior_outputs:
        ledger_pairs: list[str] = []
        for item in reversed(entity_ledger):
            if not isinstance(item, Mapping):
                continue
            producer = str(item.get("producer") or "agent")
            raw_ids = item.get("verified_ids")
            if isinstance(raw_ids, Mapping):
                for key, vals in raw_ids.items():
                    if isinstance(vals, list | tuple):
                        for val in vals[:3]:
                            pair = f"{key}={val} ({producer})"
                            if pair not in ledger_pairs and len(ledger_pairs) < 12:
                                ledger_pairs.append(pair)
        if ledger_pairs:
            volatile_parts.append("Prior Turn Verified Entities: " + ", ".join(ledger_pairs))

    if prior_outputs:
        snippet_cap = 2400 if blackboard_enabled else 600
        progress_lines: list[str] = [f"## Progress (Round {round_count}/{max_rounds})"]
        if plan_summary.strip():
            progress_lines.append(f"Plan Summary: {plan_summary.strip()}")
        if remaining_stages:
            non_empty = [list(stage) for stage in remaining_stages if stage]
            if non_empty:
                formatted_stages = " -> ".join("[" + ", ".join(s) + "]" for s in non_empty)
                progress_lines.append(f"Next Planned Stage: [{', '.join(non_empty[0])}]")
                progress_lines.append(f"Remaining Planned Stages: {formatted_stages}")
        progress_lines.append("Prior Specialist Outputs:")
        direct_unresolved: list[str] = []
        for out in prior_outputs:
            label = f"{out.agent} [{out.task_id}]" if out.task_id else out.agent
            raw_uq = out.artifacts.get("unresolved_questions")
            if isinstance(raw_uq, list | tuple):
                for q in raw_uq:
                    q_str = str(q or "").strip()
                    if q_str:
                        direct_unresolved.append(f"[{label}] {q_str}")
            if out.status == "error":
                progress_lines.append(
                    f"- [{label}] (ERROR): "
                    f"{((out.error_detail.message if out.error_detail else out.error) or 'Unknown error')[:400]}"
                )
            else:
                snippet = out.content.strip()
                if len(snippet) > snippet_cap:
                    snippet = snippet[:snippet_cap] + "...[truncated]"
                progress_lines.append(f"- [{label}] (OK): {snippet}")
        if blackboard_enabled and blackboard:
            id_rows: list[str] = []
            unresolved_rows: list[str] = []
            for entry in blackboard:
                for key, vals in entry.verified_ids.items():
                    for val in vals[:6]:
                        id_rows.append(f"{key}={val} ({entry.producer})")
                for q in entry.unresolved_questions:
                    unresolved_rows.append(f"[{entry.producer}] {q}")
            if id_rows:
                progress_lines.append("Blackboard Verified Entities: " + ", ".join(id_rows[:16]))
            if unresolved_rows:
                progress_lines.append("Unresolved Questions: " + "; ".join(unresolved_rows[:6]))
        elif direct_unresolved:
            progress_lines.append("Unresolved Questions: " + "; ".join(direct_unresolved[:6]))
        volatile_parts.append("\n".join(progress_lines))

    if handoff_requests:
        request_lines = ["## Handoff Delegation Proposals"]
        for request in handoff_requests[:8]:
            request_lines.append(
                f"- [{request.request_id}] {request.source_agent} proposes "
                f"{request.target_agent}: {request.objective} "
                f"(reason: {request.reason}; parent_task={request.parent_task_id}; "
                f"required={request.required})"
            )
        request_lines.append(
            "These are proposals only. Validate policy, scope, budget, and loop safety "
            "before creating the next DelegationPlan."
        )
        volatile_parts.append("\n".join(request_lines))

    if verification_feedback.strip():
        volatile_parts.append(
            f"## Verification Feedback (Action Required)\n{verification_feedback.strip()}"
        )

    volatile_parts.append(f"Current date: {_current_utc_date()}")

    text = build_json_system_prompt(
        role=_SUPERVISOR_ROLE,
        schema=_SUPERVISOR_SCHEMA,
        rules=SUPERVISOR_POLICY_RULES,
        static_sections=static_sections,
        volatile_sections=volatile_parts,
    )
    return versioned_text(
        PromptComposer().compose(
            DEFAULT_PROMPT_REGISTRY.get("orchestrator.supervisor"),
            sections=(("rendered", text),),
        )
    )


__all__ = ["build_supervisor_prompt"]
