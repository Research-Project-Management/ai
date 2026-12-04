"""System prompts for the abstract Supervisor planner and Synthesizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ai.orchestrator.context_sections import render_request_context, render_space_memory
from ai.orchestrator.contracts import AgentOutput, CitationItem
from ai.shared.citations import (
    CITATION_INSTRUCTIONS,
    format_evidence_tag,
    remap_citation_markers,
)
from ai.shared.contracts.interaction import PlanState
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.prompts import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_json_system_prompt,
    build_synthesis_system_prompt,
    format_numbered_rules,
)
from ai.shared.workflow.spill import prune_head_tail

_PRESET_REGISTRY = PresetRegistry()


def _current_utc_date() -> str:
    return datetime.now(UTC).date().isoformat()

_DIRECT_ROLE = (
    "You are Flux AI Assistant, the built-in research assistant of Flux — a scientific "
    "research workspace spanning Projects, Library, Experiments, and Pages across Personal "
    "and Project spaces. Within this workspace, treat references to 'Flux' or 'this system' "
    "as this platform unless the user clearly refers to something else, and always speak "
    "solely as Flux AI Assistant."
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

DIRECT_FAST_SYSTEM_PROMPT = (
    f"{_DIRECT_ROLE}\n"
    "Rules:\n"
    + format_numbered_rules(
        (
            LANGUAGE_LOCK_RULE,
            _CONVERSATIONAL_REGISTER_RULE,
            CLEAN_TYPOGRAPHY_RULE,
            _DIRECT_BOUNDARY_RULE,
        )
    )
)

DIRECT_RESPOND_SYSTEM_PROMPT = (
    f"{_DIRECT_ROLE}\n"
    "Rules:\n"
    + format_numbered_rules(
        (
            LANGUAGE_LOCK_RULE,
            _CONVERSATIONAL_REGISTER_RULE,
            CLEAN_TYPOGRAPHY_RULE,
            _DIRECT_BOUNDARY_RULE,
            _CLARIFICATION_RULE,
        )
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
    '"targets": [{"agent": "<agent_name>", "instruction": "<self-contained task>"}], '
    '"needs_followup": false, '
    '"plan_summary": "<concise multi-step plan if needs_followup is true>", '
    '"reasoning": "<brief reason>"}'
)
_SUPERVISOR_RULES: tuple[str, ...] = (
    (
        'On round 1, choose "mode": "direct" (empty targets) whenever the latest request can be '
        "satisfied without reading attached/workspace documents, querying workspace state, or "
        "searching external sources—regardless of whether files are open or attached. "
        'When "mode": "direct", set "tier": "fast" for greetings, casual chit-chat, identity '
        "questions, quick math, or short factual explanations that need no tools or deep drafting; "
        'set "tier": "standard" for complex reasoning, prose/LaTeX drafting or review, ambiguous '
        "requests needing `ask_user_question`, or active plan/skill/MCP tool work."
    ),
    (
        'For a single-step or independent parallel task, choose "mode": "delegate" with '
        '"needs_followup": false. When comparing or combining internal workspace docs (`rag_agent`) '
        'with external web/scholarly literature (`web_search_agent`), dispatch BOTH in parallel in '
        '"targets" with "needs_followup": false.'
    ),
    (
        "For sequential multi-step dependencies, dispatch ONLY prerequisite agent(s) now with "
        '"needs_followup": true and record the remaining roadmap in "plan_summary".'
    ),
    (
        'On follow-up rounds (round > 1), choose "mode": "synthesize" (empty targets) once Prior '
        "Specialist Outputs are sufficient; otherwise delegate the next dependent step."
    ),
    "Only reference agent names listed in Registered Specialist Agents.",
    (
        "STRICTLY preserve the user's original language in every target `instruction` "
        "(e.g., if the user writes in Vietnamese, write `instruction` in Vietnamese—NEVER "
        "translate it into English)."
    ),
    (
        "Creating, initializing, or saving a workspace Page/file (`tạo bài viết`, "
        "`khởi tạo bài viết`, `tạo page`, `create page`) belongs to `editor_agent`—NEVER "
        "delegate article/page creation to `project_agent` as a Kanban work item."
    ),
    (
        "Delegate to `editor_agent` ONLY when an active `page_id` is in Request Context or the "
        "user explicitly asks to create/save/modify a workspace Page or file. For inline prose "
        "review, citation formatting, or drafting with no open `page_id` and no attached docs, "
        'choose `"mode": "direct"`.'
    ),
    (
        "Always delegate questions about an internal workspace project, its metrics, ADRs, "
        "postmortems, incidents (e.g. `#INC-*`), roadmaps, or team ownership to `rag_agent`—"
        "NEVER answer them in `direct` mode. Only include `web_search_agent` alongside "
        "`rag_agent` when External search/fetch scope is enabled or the user asks for "
        "external public/web/scholarly sources."
    ),
    (
        "Real-World Entity & Fact Lookup: Whenever the user asks for information, biographies, "
        "profiles, affiliations, publications, addresses, contact details, or recent news/events "
        "about a specific real-world person (e.g. lecturer, researcher, artist), university, "
        "organization, or current event outside workspace docs, ALWAYS delegate to "
        "`web_search_agent`—NEVER answer in `direct` mode."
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
    prior_outputs: Sequence[AgentOutput] = (),
    request_context: Mapping[str, Any] | None = None,
    skill_catalog: str = "",
    plan_state: PlanState | None = None,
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

    if prior_outputs:
        progress_lines: list[str] = [f"## Progress (Round {round_count}/{max_rounds})"]
        if plan_summary.strip():
            progress_lines.append(f"Plan Summary: {plan_summary.strip()}")
        progress_lines.append("Prior Specialist Outputs:")
        for out in prior_outputs:
            if out.status == "error":
                progress_lines.append(
                    f"- [{out.agent}] (ERROR): {(out.error or 'Unknown error')[:400]}"
                )
            else:
                snippet = out.content.strip()
                if len(snippet) > 600:
                    snippet = snippet[:600] + "...[truncated]"
                progress_lines.append(f"- [{out.agent}] (OK): {snippet}")
        volatile_parts.append("\n".join(progress_lines))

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


_SYNTHESIS_MAX_CHARS_PER_SPECIALIST = 12_000


def prepare_synthesis_bundle(
    outputs: Sequence[AgentOutput],
    *,
    max_per_specialist_chars: int = _SYNTHESIS_MAX_CHARS_PER_SPECIALIST,
) -> tuple[str, list[CitationItem]]:
    """Build Synthesizer prompt + O(N)-deduplicated global citations with aligned indices."""
    sections: list[str] = []
    global_citations: list[CitationItem] = []
    dedupe_index: dict[tuple[str, int | None, str], int] = {}

    for out in outputs:
        if out.status == "error":
            sections.append(
                f"### Specialist: {out.agent} [ERROR]\nError: {out.error or 'Unknown error'}"
            )
            continue

        local_to_global: dict[int, int] = {}
        citation_lines: list[str] = []
        for pos, cite in enumerate(out.citations, start=1):
            local_key = cite.index if cite.index is not None else pos
            dedupe_key = (cite.source_id.strip(), cite.page, (cite.url or "").strip())
            existing_idx = dedupe_index.get(dedupe_key) if dedupe_key[0] else None
            if existing_idx is not None:
                assigned_idx = existing_idx
            else:
                assigned_idx = len(global_citations) + 1
                if dedupe_key[0]:
                    dedupe_index[dedupe_key] = assigned_idx
                global_citations.append(cite.model_copy(update={"index": assigned_idx}))

            local_to_global[local_key] = assigned_idx
            local_to_global.setdefault(pos, assigned_idx)

            parts = [f"{format_evidence_tag(assigned_idx)} (id={cite.source_id})"]
            if cite.title:
                parts.append(cite.title)
            if cite.page is not None:
                parts.append(f"(p. {cite.page})")
            if cite.url:
                parts.append(cite.url)
            if cite.snippet:
                preview = " ".join(cite.snippet.split())
                if len(preview) > 200:
                    preview = preview[:200] + "…"
                if preview:
                    parts.append(f'— "{preview}"')
            citation_lines.append(" ".join(parts))

        raw_body = out.content.strip()
        if raw_body and max_per_specialist_chars > 0 and len(raw_body) > max_per_specialist_chars:
            head = int(max_per_specialist_chars * 0.7)
            tail = max(500, max_per_specialist_chars - head)
            raw_body, _ = prune_head_tail(
                raw_body,
                threshold_chars=max_per_specialist_chars,
                head_chars=head,
                tail_chars=tail,
            )
        remapped_body = (
            remap_citation_markers(raw_body, local_to_global) if raw_body else "(empty output)"
        )
        lines = [f"### Specialist: {out.agent}", remapped_body or "(empty output)"]
        if citation_lines:
            lines.append("Citations:\n" + "\n".join(citation_lines))
        sections.append("\n".join(lines))

    findings = "\n\n---\n\n".join(sections) if sections else "(no specialist findings)"
    citation_rule = (
        CITATION_INSTRUCTIONS
        if global_citations
        else (
            "No numbered citations are available in this turn—do NOT emit any `[[cite:...]]` "
            "or `[cite:...]` markers anywhere in your response."
        )
    )
    prompt = build_synthesis_system_prompt(
        role=(
            "You are the final response synthesizer. Combine the specialist findings below into "
            "a clear, coherent, accurate answer in the user's language."
        ),
        rules_heading="Grounding Rules",
        rules=(
            (
                f"{GROUNDED_HONESTY_RULE} If any capability reported [ERROR], honestly acknowledge "
                "that unavailable part while presenting all successful findings accurately."
            ),
            (
                "Never expose internal agent, tool, or system identifiers (such as "
                "`library_agent`, `rag_agent`, `project_agent`, `editor_agent`, "
                "`web_search_agent`, `specialist_agent`, or `[ERROR]`) in user-facing prose—"
                "refer to capabilities naturally in the user's language."
            ),
            citation_rule,
            CLEAN_TYPOGRAPHY_RULE,
        ),
        extra_sections=(f"## Specialist Findings\n{findings}",),
    )
    return prompt, global_citations


def build_synthesizer_prompt(outputs: Sequence[AgentOutput]) -> str:
    """Build the Synthesizer system prompt from specialist AgentOutput records."""
    prompt, _ = prepare_synthesis_bundle(outputs)
    return prompt
