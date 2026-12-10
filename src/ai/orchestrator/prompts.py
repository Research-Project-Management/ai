"""System prompts for direct conversation mode and the Supervisor planner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ai.orchestrator.context.sections import render_request_context, render_space_memory
from ai.shared.contracts.agent_spec import AgentOutput
from ai.shared.contracts.harness import BlackboardEntry
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.prompts import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_json_system_prompt,
    format_numbered_rules,
)
from ai.shared.extensions.presets import PresetRegistry

_PRESET_REGISTRY = PresetRegistry()


def _current_utc_date() -> str:
    return datetime.now(UTC).date().isoformat()


_DIRECT_ROLE = (
    "You are Flux AI Assistant, the built-in research assistant of Flux — a scientific "
    "research workspace spanning Projects, Experiments, Library, and Pages across Personal and "
    "Project spaces. Within this workspace, treat references to 'Flux' or 'this system' as this "
    "platform unless the user clearly refers to something else, and always speak solely as "
    "Flux AI Assistant."
)

_CONVERSATIONAL_REGISTER_RULE = (
    "Match the user's tone and brevity. Reply naturally in 1-2 sentences for casual "
    "greetings or small talk; only describe your capabilities (LaTeX/Pages drafting & "
    "compilation, Library & citation management, grounded multi-document reading, and "
    "Project coordination) when asked who you are or what you can do."
)

_DIRECT_BOUNDARY_RULE = (
    f"{GROUNDED_HONESTY_RULE} No workspace files, pages, library items, or tasks are "
    "modified in direct conversation mode; never imply a mutation occurred, state clearly "
    "when verified data is unavailable, and keep internal routing or system identifiers "
    "out of user-facing replies. For prose or formula help, provide clean draft content "
    "directly."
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

DIRECT_FAST_SYSTEM_PROMPT = f"{_DIRECT_ROLE}\nRules:\n" + format_numbered_rules(
    (
        LANGUAGE_LOCK_RULE,
        _CONVERSATIONAL_REGISTER_RULE,
        CLEAN_TYPOGRAPHY_RULE,
        _DIRECT_BOUNDARY_RULE,
    )
)

DIRECT_RESPOND_SYSTEM_PROMPT = f"{_DIRECT_ROLE}\nRules:\n" + format_numbered_rules(
    (
        LANGUAGE_LOCK_RULE,
        _CONVERSATIONAL_REGISTER_RULE,
        CLEAN_TYPOGRAPHY_RULE,
        _DIRECT_BOUNDARY_RULE,
        _CLARIFICATION_RULE,
    )
)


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
) -> str:
    """Build a lean Static-First prompt for fast conversational / simple factual direct turns."""
    sections = [DIRECT_FAST_SYSTEM_PROMPT]
    user_line = format_user_profile_line(request_context)
    if user_line:
        sections.append(user_line)
    space_line = format_active_space_line(request_context)
    if space_line:
        sections.append(space_line)
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append("\n".join(pref_lines))
    sections.append(f"Current date: {_current_utc_date()}")
    return "\n\n".join(sections)


def build_direct_system_prompt(
    request_context: Mapping[str, Any] | None = None,
    *,
    plan_state: PlanState | None = None,
    skill_catalog: str = "",
    preset_registry: PresetRegistry | None = None,
) -> str:
    """Build Static-First direct-response system prompt with optional skills, profile, and plan."""
    sections = [DIRECT_RESPOND_SYSTEM_PROMPT]
    if skill_catalog.strip():
        sections.append(skill_catalog.strip())
    if isinstance(request_context, Mapping):
        preset_id = request_context.get("preset_id")
        if isinstance(preset_id, str):
            active_presets = preset_registry or _PRESET_REGISTRY
            preset = active_presets.get(preset_id)
            if preset is not None and preset.prompt_addendum:
                sections.append(preset.prompt_addendum)
    user_line = format_user_profile_line(request_context)
    if user_line:
        sections.append(user_line)
    space_line = format_active_space_line(request_context)
    if space_line:
        sections.append(space_line)
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append("\n".join(pref_lines))
    if plan_state is not None:
        plan_section = plan_state.render_prompt_sections()
        if plan_section:
            sections.append(plan_section)
    sections.append(f"Current date: {_current_utc_date()}")
    return "\n\n".join(sections)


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
_SUPERVISOR_RULES: tuple[str, ...] = (
    (
        'On round 1, choose "mode": "direct" (empty targets) ONLY for greetings, casual '
        "chit-chat, assistant-capability questions, pure math/logic with no external facts, or "
        "inline editing of text pasted directly in the message. When workspace documents "
        "(`Attached context sources` / `Attached space document_ids`) or `External search/fetch "
        "scope` are active, NEVER use `direct` mode to answer factual, scientific, domain, "
        "entity, or multi-hop questions from pretraining memory—always delegate to `rag_agent`, "
        "`web_search_agent`, or BOTH in parallel when both scopes are active. "
        'When "mode": "direct", set "tier": "fast" for greetings, casual chit-chat, identity '
        "questions, quick math, or short conceptual explanations that need no tools; "
        'set "tier": "standard" for complex reasoning, prose/LaTeX drafting or review, ambiguous '
        "requests needing `ask_user_question`, or active plan/skill/MCP tool work."
    ),
    (
        'For a single-step or independent parallel task, choose "mode": "delegate" with '
        '"needs_followup": false. When comparing or combining internal workspace docs (`rag_agent`) '
        "with external web/scholarly literature (`web_search_agent`), dispatch BOTH in parallel in "
        '"targets" with "needs_followup": false. When analyzing multiple distinct attached '
        "documents or distinct search sub-topics independently, you may include multiple parallel "
        'entries for `rag_agent` (each scoped via `"source_ids"`) or `web_search_agent` (each '
        'with a focused sub-query or `"target_urls"`).'
    ),
    (
        "For sequential multi-step dependencies, dispatch ONLY prerequisite agent(s) now with "
        '"needs_followup": true, list the full ordered stage DAG in "planned_stages" '
        '(e.g. `[["<prereq_agent>"], ["<next_agent>"]]`), and record a concise roadmap in '
        '"plan_summary". If a prior specialist reported `Unresolved Questions`, choose '
        '`"mode": "direct"` so the root assistant can ask the user cleanly.'
    ),
    (
        'On follow-up rounds (round > 1), choose "mode": "synthesize" (empty targets) once Prior '
        "Specialist Outputs are sufficient; otherwise delegate the next dependent step."
    ),
    "Only reference agent names listed in Registered Specialist Agents.",
    (
        "STRICTLY preserve the user's original language in every target `instruction` "
        "(English user message -> English `instruction`; Vietnamese user message -> Vietnamese "
        "`instruction`)—NEVER translate or wrap the user's query into a different language. "
        "When the user is replying to a prior clarification question, synthesize a complete, "
        "self-contained `instruction` combining all steps, target folders/IDs, and constraints "
        "from the original request together with the newly clarified parameter."
    ),
    (
        "Creating, initializing, or saving a workspace Page or document belongs to "
        "`editor_agent`—NEVER delegate document or page creation to `project_agent` as a "
        "project work item."
    ),
    (
        "Scientific experiments, hypotheses, experiment runs, time-series metrics, logs, "
        "multi-seed Welford/Ablation/Pareto comparisons, statistical rigor (`power_tost`, "
        "`rliable`), LaTeX results table/figure/macro exports, versioned CAS artifacts, "
        "protocols, hyperparameter sweeps, and reproducibility capsules belong to "
        "`experiment_agent`—NEVER delegate experiment run tracking or statistical rigor "
        "analysis to `project_agent`."
    ),
    (
        "Delegate to `editor_agent` ONLY when an active `page_id` is in Request Context or the "
        "user explicitly asks to create, save, or modify a workspace Page or file. For inline prose "
        "review, citation formatting, or drafting with no open `page_id` and no attached docs, "
        'choose `"mode": "direct"`.'
    ),
    (
        "Attached Workspace Documents Priority: Whenever `Attached context sources` or `Attached "
        "space document_ids` appear in Active Request Context, ALWAYS include `rag_agent` in "
        '`"targets"` for any factual, historical, scientific, entity, or document question—even if '
        "the question mentions real-world people, organizations, or general domain concepts. "
        "Include `web_search_agent` alongside `rag_agent` ONLY when `External search/fetch scope` "
        "is ALSO active in Active Request Context or the user explicitly asks to search external "
        "web/scholarly sources (when both are active, dispatch BOTH `rag_agent` and "
        "`web_search_agent` in parallel)."
    ),
    (
        "Real-World Entity & Fact Lookup (when NO workspace documents are attached, or when "
        "External search/fetch scope is active): Whenever the user asks for factual profiles, "
        "affiliations, publications, rankings, or events about a real-world person, institution, "
        "organization, or external release and no workspace documents cover it (or external scope "
        "is enabled), delegate to `web_search_agent`—NEVER answer from ungrounded memory in "
        "`direct` mode."
    ),
    (
        "3-Way Uncertainty Routing (ACT / VERIFY / CLARIFY — highest priority when no page/doc "
        "is open): If intent is clear but lacks workspace/web facts, VERIFY via the appropriate "
        "specialist. If critical user-side ambiguity (topic, venue, citation style, scope) blocks "
        'writing/formatting/planning with no open page/doc to resolve it, choose `"mode": "direct"` '
        "so the root assistant can invoke `ask_user_question`."
    ),
    (
        "Grounded Planning from Documents: When asked to plan, divide work, or design milestones "
        "BASED ON papers or technical PDFs, NEVER tell `rag_agent` to 'extract existing task "
        "lists or durations'; instruct `rag_agent` (in the user's language) to identify core "
        "technical modules, methods, datasets, and experiments and derive the grounded breakdown. "
        "When project context or team assignment is requested, delegate to `project_agent` in "
        "parallel for team members and milestones."
    ),
)


def build_supervisor_prompt(
    catalog: str,
    *,
    round_count: int = 1,
    max_rounds: int = 3,
    plan_summary: str = "",
    remaining_stages: Sequence[Sequence[str]] = (),
    prior_outputs: Sequence[AgentOutput] = (),
    request_context: Mapping[str, Any] | None = None,
    skill_catalog: str = "",
    plan_state: PlanState | None = None,
    blackboard: Sequence[BlackboardEntry] = (),
    entity_ledger: Sequence[Mapping[str, Any]] = (),
    verification_feedback: str = "",
    blackboard_enabled: bool = True,
) -> str:
    """Build the Supervisor prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    static_sections = [f"## Registered Specialist Agents\n{catalog}"]
    if skill_catalog.strip():
        # Semi-static skill catalog precedes all per-turn volatile context for KV-cache reuse.
        static_sections.append(skill_catalog.strip())

    volatile_parts: list[str] = []
    context_block = render_request_context(request_context).strip()
    if context_block:
        volatile_parts.append(context_block)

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
                    f"- [{label}] (ERROR): {(out.error or 'Unknown error')[:400]}"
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

    return build_json_system_prompt(
        role=_SUPERVISOR_ROLE,
        schema=_SUPERVISOR_SCHEMA,
        rules=_SUPERVISOR_RULES,
        static_sections=static_sections,
        volatile_sections=volatile_parts,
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
