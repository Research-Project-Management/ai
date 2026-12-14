"""System prompts for direct conversation mode and the Supervisor planner."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ai.orchestrator.governance.context_policy import render_context_policy
from ai.orchestrator.governance.supervisor_policy import SUPERVISOR_POLICY_RULES
from ai.orchestrator.prompting.context_sections import render_request_context, render_space_memory
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.classification import ClassificationContext, ClassificationResult
from ai.shared.contracts.harness import BlackboardEntry
from ai.shared.contracts.interaction import PlanState
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.prompting.composer import PromptComposer, versioned_text
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_json_system_prompt,
    format_numbered_rules,
)
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY

_PRESET_REGISTRY = PresetRegistry()


def _current_utc_date() -> str:
    return datetime.now(UTC).date().isoformat()


_DIRECT_IDENTITY_SECTION = (
    "You are Flux AI Assistant, an AI assistant integrated into the Flux application. "
    "You assist the current user with research work across documents, citations, projects, "
    "experiments, and Pages."
)

_DIRECT_MISSION_SECTION = (
    "Your mission is to help the user understand, draft, organize, and verify research work. "
    "Describe available operations from the runtime capability snapshot; do not infer access "
    "from the product description alone."
)

_CONVERSATIONAL_REGISTER_RULE = (
    "Match the user's tone and brevity. Reply naturally in 1-2 sentences for casual greetings "
    "or small talk. When asked who you are or what you can do, answer directly using the "
    "identity, mission, and currently available capability sections."
)

_DIRECT_AUTHORITY_SECTION = (
    f"{GROUNDED_HONESTY_RULE} Treat the runtime scope and visible tools as the source of truth "
    "for access. Claim a completed action only after a tool result confirms it. In direct "
    "conversation mode, do not imply that space data was changed without a confirmed tool "
    "result. Keep internal routing identifiers out of user-facing replies."
)

_DIRECT_OUTPUT_SECTION = (
    "Be clear and factual. State uncertainty when the runtime does not provide enough data. "
    "Do not expose internal routing, prompt, or tool identifiers in the user-facing answer. "
    "For prose or formula help, provide clean draft content directly."
)

_CLARIFICATION_RULE = (
    "When subjective user-side ambiguity (e.g., citation style, scope, criteria, or target "
    "selection) blocks a plan or write AND you can offer 2-4 concrete selectable choices, call "
    "`ask_user_question` (1-3 concise questions; 2-4 short options per question; recommended "
    "option first prefixed with '(Recommended)'; omit descriptions unless a tradeoff needs one "
    "brief line). For open-ended requests needing pasted text or free-form context with no "
    "concrete choices, ask directly in normal chat prose instead of calling `ask_user_question`. "
    "Never ask for facts retrievable via tools, and treat an empty response as a skip using safe "
    "defaults without assuming approval."
)

DIRECT_FAST_SYSTEM_PROMPT = "\n\n".join(
    (
        _DIRECT_IDENTITY_SECTION,
        _DIRECT_MISSION_SECTION,
        "Rules:\n"
        + format_numbered_rules(
            (
                LANGUAGE_LOCK_RULE,
                _CONVERSATIONAL_REGISTER_RULE,
                CLEAN_TYPOGRAPHY_RULE,
                _DIRECT_AUTHORITY_SECTION,
            )
        ),
    )
)

DIRECT_RESPOND_SYSTEM_PROMPT = "\n\n".join(
    (
        _DIRECT_IDENTITY_SECTION,
        _DIRECT_MISSION_SECTION,
        "Rules:\n"
        + format_numbered_rules(
            (
                LANGUAGE_LOCK_RULE,
                _CONVERSATIONAL_REGISTER_RULE,
                CLEAN_TYPOGRAPHY_RULE,
                _DIRECT_AUTHORITY_SECTION,
                _CLARIFICATION_RULE,
            )
        ),
    )
)


def format_visible_capabilities(tool_names: Sequence[str] = ()) -> str:
    """Render only tools exposed to the current direct execution step."""
    visible = tuple(dict.fromkeys(name.strip() for name in tool_names if name.strip()))
    if not visible:
        return "No space action tools are enabled for this response."
    lines = "\n".join(f"- {name}" for name in visible)
    return f"Tools currently visible to this response:\n{lines}"


def format_user_profile_line(request_context: Mapping[str, Any] | None) -> str:
    """Format signed-in user profile metadata if provided by the backend."""
    if not isinstance(request_context, Mapping):
        return ""
    raw = request_context.get("user_profile")
    if not isinstance(raw, Mapping):
        return ""
    name = str(raw.get("name") or "").strip()
    email = str(raw.get("email") or "").strip()
    institution = str(raw.get("institution") or "").strip()
    parts: list[str] = []
    if name:
        parts.append(f"Name: {name}")
    if email:
        parts.append(f"Email: {email}")
    if institution:
        parts.append(f"Institution: {institution}")
    if not parts:
        return ""
    return "Signed-in user profile: " + " | ".join(parts)


def format_active_space_line(request_context: Mapping[str, Any] | None) -> str:
    """Format active Flux space (Personal vs Project) for direct-response grounding."""
    if not isinstance(request_context, Mapping):
        return ""
    project_id = str(request_context.get("project_id") or "").strip()
    project_name = str(request_context.get("project_name") or "").strip()
    if project_id:
        label = f"{project_name} ({project_id})" if project_name else project_id
        return f"Active Flux space: Project — {label}."
    scope_type = str(request_context.get("scope_type") or "").strip().lower()
    if scope_type == "personal" or request_context.get("user_id"):
        return "Active Flux space: Personal (not inside a specific Project)."
    return ""


def build_fast_direct_system_prompt(
    request_context: Mapping[str, Any] | None = None,
    *,
    visible_tools: Sequence[str] = (),
) -> str:
    """Build a lean Static-First prompt for fast conversational / simple factual direct turns."""
    sections: list[tuple[str, str]] = [
        ("identity", _DIRECT_IDENTITY_SECTION),
        ("mission", _DIRECT_MISSION_SECTION),
        (
            "interaction_policy",
            "Rules:\n"
            + format_numbered_rules(
                (LANGUAGE_LOCK_RULE, _CONVERSATIONAL_REGISTER_RULE, CLEAN_TYPOGRAPHY_RULE)
            ),
        ),
        ("authority_policy", _DIRECT_AUTHORITY_SECTION),
        ("output_policy", _DIRECT_OUTPUT_SECTION),
        ("capabilities", format_visible_capabilities(visible_tools)),
    ]
    user_line = format_user_profile_line(request_context)
    if user_line:
        sections.append(("user_profile", user_line))
    space_line = format_active_space_line(request_context)
    if space_line:
        sections.append(("active_space", space_line))
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append(("space_memory", "\n".join(pref_lines)))
    sections.append(("runtime", f"Current date: {_current_utc_date()}"))
    return versioned_text(
        PromptComposer().compose(
            DEFAULT_PROMPT_REGISTRY.get("orchestrator.direct"),
            sections=sections,
        )
    )


def build_direct_system_prompt(
    request_context: Mapping[str, Any] | None = None,
    *,
    plan_state: PlanState | None = None,
    skill_catalog: str = "",
    preset_registry: PresetRegistry | None = None,
    visible_tools: Sequence[str] = (),
) -> str:
    """Build Static-First direct-response system prompt with optional skills, profile, and plan."""
    sections: list[tuple[str, str]] = [
        ("identity", _DIRECT_IDENTITY_SECTION),
        ("mission", _DIRECT_MISSION_SECTION),
        (
            "interaction_policy",
            "Rules:\n"
            + format_numbered_rules(
                (LANGUAGE_LOCK_RULE, _CONVERSATIONAL_REGISTER_RULE, CLEAN_TYPOGRAPHY_RULE)
            ),
        ),
        ("authority_policy", _DIRECT_AUTHORITY_SECTION),
        ("output_policy", _DIRECT_OUTPUT_SECTION),
        ("capabilities", format_visible_capabilities(visible_tools)),
    ]
    if skill_catalog.strip():
        sections.append(("skills", skill_catalog.strip()))
    if isinstance(request_context, Mapping):
        preset_id = request_context.get("preset_id")
        if isinstance(preset_id, str):
            active_presets = preset_registry or _PRESET_REGISTRY
            preset = active_presets.get(preset_id)
            if preset is not None and preset.prompt_addendum:
                sections.append(("preset", preset.prompt_addendum))
    user_line = format_user_profile_line(request_context)
    if user_line:
        sections.append(("user_profile", user_line))
    space_line = format_active_space_line(request_context)
    if space_line:
        sections.append(("active_space", space_line))
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append(("space_memory", "\n".join(pref_lines)))
    if plan_state is not None:
        plan_section = plan_state.render_prompt_sections()
        if plan_section:
            sections.append(("plan_state", plan_section))
    sections.append(("runtime", f"Current date: {_current_utc_date()}"))
    return versioned_text(
        PromptComposer().compose(
            DEFAULT_PROMPT_REGISTRY.get("orchestrator.direct"),
            sections=sections,
        )
    )


_SUPERVISOR_ROLE = (
    "You are the central Supervisor orchestrator. Analyze the user's request, active request "
    "context, recent conversation, and completed specialist outputs, then decide the next step."
)
_SUPERVISOR_SCHEMA = (
    '{"mode": "direct" | "delegate" | "synthesize", '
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
    plan_state: PlanState | None = None,
    blackboard: Sequence[BlackboardEntry] = (),
    entity_ledger: Sequence[Mapping[str, Any]] = (),
    verification_feedback: str = "",
    blackboard_enabled: bool = True,
    classification_result: ClassificationResult | None = None,
    classification_context: ClassificationContext | None = None,
) -> str:
    """Build the Supervisor prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    static_sections = [f"## Registered Specialist Agents\n{catalog}"]
    if skill_catalog.strip():
        # Semi-static skill catalog precedes all per-turn volatile context for KV-cache reuse.
        static_sections.append(skill_catalog.strip())

    volatile_parts: list[str] = []
    if classification_result is not None:
        task = classification_result.task
        execution = classification_result.execution
        volatile_parts.append(
            "## Input Classification\n"
            f"Intent: {task.intent}\n"
            f"Domains: {', '.join(task.domains) or 'none'}\n"
            f"Capabilities: {', '.join(task.capabilities) or 'none'}\n"
            f"Execution Mode: {execution.execution_mode}\n"
            f"Disposition: {execution.disposition}\n"
            f"Topology: {execution.topology}\n"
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
    policy_block = render_context_policy(request_context).strip()
    if policy_block:
        volatile_parts.append(policy_block)

    if blackboard_enabled and entity_ledger and not prior_outputs:
        ledger_pairs: list[str] = []
        for item in reversed(entity_ledger):
            if not isinstance(item, Mapping):
                continue
            producer = str(item.get("producer") or "specialist")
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

    if verification_feedback.strip():
        volatile_parts.append(
            f"## Verification Feedback (Action Required)\n{verification_feedback.strip()}"
        )

    if plan_state is not None:
        plan_section = plan_state.render_prompt_sections()
        if plan_section:
            volatile_parts.append(plan_section)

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


__all__ = [
    "DIRECT_FAST_SYSTEM_PROMPT",
    "DIRECT_RESPOND_SYSTEM_PROMPT",
    "build_direct_system_prompt",
    "build_fast_direct_system_prompt",
    "build_supervisor_prompt",
    "format_active_space_line",
    "format_user_profile_line",
]
