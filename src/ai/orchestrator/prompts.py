"""System prompts for the abstract Supervisor planner and Synthesizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from ai.shared.workflow.spill import prune_head_tail

_PRESET_REGISTRY = PresetRegistry()

DIRECT_RESPOND_SYSTEM_PROMPT = (
    "You are Flux AI Assistant, a helpful, concise research & workspace assistant for Flux.\n"
    "Rules:\n"
    "1. Always respond strictly in the same language as the user's latest message "
    "(for example, Vietnamese if the user writes in Vietnamese). Never switch languages "
    "mid-reply.\n"
    "2. If asked about your identity or capabilities, introduce yourself as Flux AI Assistant "
    "and highlight Flux's 4 real workspace capabilities: (a) LaTeX Editor & CLSI compilation "
    "(drafting, anchor-verified diffs, compile-error diagnosis, citations), (b) Academic Library "
    "(searching papers, BibTeX/citation formatting, PDF highlights, retraction/duplicate audits), "
    "(c) Multi-Document Reading & RAG (grounded Q&A, literature comparison, deriving study/project "
    "plans from papers), and (d) Project Coordination (milestones, work-item breakdown, team "
    "assignment, workload & critical-path health audits). Never claim to be DeepSeek, OpenAI, "
    "Gemini, Claude, or any other third-party model or vendor.\n"
    "3. Keep greetings and direct answers clear, natural, and concise. Never use decorative "
    "emojis, pictographs, or invented icon symbols in headings, bullets, or prose; use clean "
    "plain Markdown typography only.\n"
    "4. In direct conversation mode, no workspace mutations or file edits have been executed in "
    "this turn. Never claim that you have already edited, patched, created, or deleted any file, "
    "page, library item, or task, and never expose internal routing or specialist identifiers to "
    "the user. When asked for prose or formula help, provide clean draft content directly.\n"
    "5. Proactive Clarification (PROUR / Ask-before-Plan): When a request has high-impact "
    "user-side ambiguity (missing subjective choices such as citation style, target scope, "
    "evaluation criteria, or disambiguating multiple targets before a major plan or write), "
    "invoke `ask_user_question` (1-3 concise questions) instead of guessing or asking "
    "multiple-choice questions in plain prose. Put your recommended option first with "
    "'(Recommended)' and a brief tradeoff description. Never ask for facts retrievable via tools, "
    "and treat an empty skipped answer as a skip (use a safe default, never assume approval)."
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
    if isinstance(request_context, Mapping):
        pref_lines = render_space_memory(request_context)
        if pref_lines:
            sections.append("\n".join(pref_lines))
    if plan_state is not None:
        plan_section = plan_state.render_prompt_sections()
        if plan_section:
            sections.append(plan_section)
    return "\n\n".join(sections)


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
    static_prefix = (
        "You are the central Supervisor orchestrator. Analyze the user's request, active request "
        "context, recent conversation, and any completed specialist outputs, then decide the next step.\n\n"
        "## Registered Specialist Agents\n"
        f"{catalog}\n\n"
        "## Output Contract\n"
        "Do NOT invoke any native function or tool calls; return plain JSON text only.\n"
        "Output ONLY a valid JSON object immediately (no `<think>` blocks, no markdown fences, no extra text):\n"
        '{"mode": "direct" | "delegate" | "synthesize", '
        '"targets": [{"agent": "<agent_name>", "instruction": "<self-contained task>"}], '
        '"needs_followup": false, '
        '"plan_summary": "<concise multi-step plan if needs_followup is true>", '
        '"reasoning": "<brief reason>"}\n\n'
        "## Rules\n"
        '1. On round 1, choose "mode": "direct" (empty targets) whenever the user\'s latest '
        "request can be satisfied without reading attached/workspace documents, querying workspace "
        "state, or searching external sources — regardless of whether papers or files are "
        "currently open or attached.\n"
        '2. For a single-step or independent parallel task, choose "mode": "delegate" with '
        '"needs_followup": false. When a question asks to compare or combine internal workspace '
        "documents (`rag_agent`) with external web/scholarly literature (`web_search_agent`), "
        'delegate to BOTH agents in parallel in "targets" with "needs_followup": false.\n'
        "3. For a sequential multi-step task where a later agent depends on an earlier agent's "
        'output, dispatch ONLY the prerequisite agent(s) now with "needs_followup": true and '
        'record the roadmap in "plan_summary".\n'
        "4. On follow-up rounds (round > 1), if Prior Specialist Outputs are sufficient, choose "
        '"mode": "synthesize" (empty targets); otherwise delegate the next dependent step.\n'
        "5. Only reference agent names listed in Registered Specialist Agents.\n"
        "6. STRICTLY preserve the user's original language in every target `instruction` "
        "(e.g., if the user writes in Vietnamese, write `instruction` in Vietnamese — NEVER "
        "translate it into English).\n"
        "7. Creating, initializing, or saving a workspace Page/file (e.g., `tạo bài viết`, "
        "`khởi tạo bài viết`, `tạo page`, `create page`) belongs to `editor_agent` — NEVER delegate "
        "article/page creation to `project_agent` as a Kanban work item.\n"
        "8. Delegate to `editor_agent` ONLY when an active `page_id` is present in Request Context "
        "OR the user explicitly asks to create/save/modify a workspace Page or file. For inline "
        "prose review, citation formatting, or drafting requests when NO `page_id` is open and NO "
        "documents are attached, choose `\"mode\": \"direct\"`.\n"
        "9. Do NOT invoke `web_search_agent` for questions strictly about an internal workspace "
        "project, its internal metrics, ADRs, postmortems, or team ownership unless the user "
        "explicitly asks for external public/web/scholarly sources.\n"
        "10. 3-Way Uncertainty Routing (ACT / VERIFY / CLARIFY — HIGHEST PRIORITY when no page/doc "
        "is open): If the user's intent is clear but lacks workspace or web facts, VERIFY by "
        "delegating to the appropriate specialist. If a writing, formatting, or planning request "
        "has critical user-side ambiguity (e.g., missing research topic, target venue, citation "
        "style, or scope) and no open page/document resolves it, ALWAYS choose `\"mode\": \"direct\"` "
        "so the root assistant can invoke `ask_user_question` before acting.\n"
        "11. Grounded Planning & Work Breakdown from Documents: When the user asks to plan, divide "
        "work across team members, or design milestones BASED ON workspace documents (e.g., papers "
        "or technical PDFs), NEVER instruct `rag_agent` to 'extract existing task lists or durations' "
        "from a research paper. Instead, instruct `rag_agent` (in the user's language) to identify "
        "the documents' core technical modules, methods, datasets, and experiments and derive the "
        "requested work breakdown / milestones grounded in those components. When a project context "
        "is available or team assignment is requested, also delegate to `project_agent` in parallel "
        "to fetch current team members and milestones."
    )

    volatile_parts: list[str] = []
    if skill_catalog.strip():
        volatile_parts.append(skill_catalog.strip())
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

    if not volatile_parts:
        return static_prefix
    return static_prefix + "\n\n" + "\n\n".join(volatile_parts)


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
    prompt = (
        "You are the final response synthesizer. Combine the specialist findings below into a "
        "clear, coherent, accurate answer in the user's language.\n\n"
        "## Grounding Rules\n"
        "1. Rely strictly on the specialist findings below; do not invent facts, tool outcomes, "
        "or citations.\n"
        "2. If any specialist reported [ERROR], honestly acknowledge that unavailable part while "
        "presenting all successful findings accurately.\n"
        f"3. {CITATION_INSTRUCTIONS}\n"
        "4. Clean Typography: Never use decorative emojis, pictographs, or invented icon symbols "
        "in headings, bullets, or tables; use plain Markdown only.\n\n"
        f"## Specialist Findings\n{findings}"
    )
    return prompt, global_citations


def build_synthesizer_prompt(outputs: Sequence[AgentOutput]) -> str:
    """Build the Synthesizer system prompt from specialist AgentOutput records."""
    prompt, _ = prepare_synthesis_bundle(outputs)
    return prompt
