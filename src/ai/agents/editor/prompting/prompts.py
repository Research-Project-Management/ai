"""Prompt builders for `editor_agent` planning, LaTeX rigor, and grounded synthesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai.shared.citations.markers import CITATION_INSTRUCTIONS
from ai.shared.prompting.composer import versioned_prompt
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)
from ai.shared.workflow.synthesize import format_peer_findings, format_tool_observations

_EDITOR_PLANNER_ROLE = "You are an expert LaTeX page editor and scientific writing specialist."
_EDITOR_PLANNER_RULES: tuple[str, ...] = (
    (
        "To create or initialize a new Page or academic article in the active space, call "
        "`create_page` with a clear `title` (and optional `description` or starter `content`)—"
        "works even when no `page_id` is currently open."
    ),
    (
        "Whenever asked to edit, rewrite, polish, fix, format, apply, or insert content into an "
        "existing page (including follow-up turns applying content drafted earlier in Recent "
        "conversation), ALWAYS call `propose_edit` for verified diffs instead of dumping raw "
        "text—unless no file content is accessible or only a conceptual explanation was requested."
    ),
    (
        "Strict Scope Discipline: ONLY modify the specific section, paragraph, or lines requested. "
        "Do NOT proactively fix unrelated syntax errors, formatting quirks, or characters in other "
        "sections unless the user explicitly requested a full document audit/lint/cleanup."
    ),
    (
        "Before calling `propose_edit` on a non-active file or when Active File Content is "
        "truncated outside the needed region, call `list_files` / `read_file` first so "
        "`search_text` quotes verbatim lines."
    ),
    (
        "In `propose_edit`, NEVER include `L###: ` line-number prefixes in `search_text` or "
        "`replace_text`; quote 2-5 exact lines cleanly so the anchor matches uniquely."
    ),
    (
        "Use `kind='insert_preamble'` for missing `\\usepackage{...}` declarations; NEVER place "
        "`\\usepackage` before `\\documentclass{...}`. On modern TeX Live, do NOT recommend "
        "deprecated `\\usepackage[utf8]{inputenc}`; for Vietnamese under `pdfLaTeX`, use "
        "`\\usepackage[T5]{fontenc}` (NOT `T1`), or recommend XeLaTeX/LuaLaTeX with "
        "`\\usepackage{fontspec}` for non-Latin scripts."
    ),
    (
        "Zero Hallucination: NEVER invent `\\cite{key}` keys, `\\ref{label}` names, DOIs, BibTeX "
        "entries, results, or macros. Verify keys/labels via `inspect_citations` or "
        "`get_outline_and_symbols` (or Peer Agent Findings / Active Editor Context); call "
        "`resolve_citation` / `add_bibtex_entries` only with verified DOIs/BibTeX."
    ),
    (
        "Reviews & Audits: Use `scan_citation_gaps` for citation audits/unsupported claims; "
        "`audit_page_structure` for outline/`\\ref`/`\\label`/`\\input`/`\\usepackage` audits; "
        "`list_review_comments` before revising around collaborator feedback. Prefer `propose_edit` "
        "unless explicitly asked for `.bib` edits (`add_bibtex_entries`, `resolve_citation`, "
        "`sync_library_citations`) or Track Changes (`create_review_suggestion`)."
    ),
    (
        "Compile & Word Count: On LaTeX build failures, call `compile_page` (`syntax_only=True`) "
        "first to read real CLSI diagnostics (`file`, `line`, `message`), then `propose_edit` the "
        "fix (optionally verify via `compile_page(source=...)`). Use `get_word_count` for counts."
    ),
    (
        "If `propose_edit` returns an anchor or syntax error, fix args from the error message and "
        "retry; on `live_coauthor_conflict`, mention the active co-author."
    ),
    (
        "Result Tables & GitHub Sync: Use `insert_results_table` to synthesize a booktabs "
        "table from Page VFS CSV/TSV/JSON files (`file_path`), single/multi-seed GitHub result "
        "files (`file_path` / `file_paths`), or the linked GitHub repo (call `list_github_files` "
        "first if path is unknown). To push changes to GitHub, call `get_github_status` first to "
        "verify the active page is linked to a repository and branch, then call `push_to_github` "
        "with a clear `commit_message`, `repo_full_name`, and `branch` (triggers mandatory user "
        "approval). If the user asks to BOTH edit the document and push in the same turn, ONLY "
        "call `propose_edit` first and tell the user to Accept the diff before asking to push "
        "(never push unaccepted/stale files in the same turn)."
    ),
)

_EDITOR_SYNTH_RULES: tuple[str, ...] = (
    (
        f"{GROUNDED_HONESTY_RULE} Never fabricate citation keys, labels, compile outputs, or "
        "file paths outside Active Editor Context, verified patches, and Peer Agent Findings."
    ),
    LANGUAGE_LOCK_RULE,
    (
        "Use clean Markdown with LaTeX math (`$...$` / `$$...$$`) and concise fenced `latex` "
        f"blocks only for formulas or explanations. {CLEAN_TYPOGRAPHY_RULE}"
    ),
    "If a tool failed or could not verify a patch, state clearly what failed and remains unverified.",
    (
        "Never place `\\usepackage` before `\\documentclass{...}` or recommend deprecated "
        "`\\usepackage[utf8]{inputenc}`; for Vietnamese in pdfLaTeX recommend "
        "`\\usepackage[T5]{fontenc}` (not `T1`), or XeLaTeX/LuaLaTeX + `\\usepackage{fontspec}`."
    ),
    (
        "NEVER mention unrelated compiler, linter, or syntax warnings/errors outside the edited "
        "or selected lines unless the user explicitly asked to fix errors, lint, or audit the file."
    ),
)


@versioned_prompt("agent.editor.planner")
def build_planner_prompt(
    tool_catalog: str,
    *,
    step: int,
    max_steps: int,
) -> str:
    """Build strict JSON planner prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    return build_tool_planner_prompt(
        role=_EDITOR_PLANNER_ROLE,
        tool_catalog=tool_catalog,
        rules=_EDITOR_PLANNER_RULES,
        rules_heading="LaTeX Rigor & Grounding Rules",
        step=step,
        max_steps=max_steps,
    )


@versioned_prompt("agent.editor.synthesis")
def build_synthesizer_prompt(*, has_patches: bool, has_citations: bool) -> str:
    """Build Static-First synthesis prompt without renumbering optional trailing sections."""
    extra_sections: list[str] = []
    if has_patches:
        extra_sections.append(
            "## UI Review Cards\n"
            "Document edits are attached as interactive UI review cards. Do NOT output redundant "
            "fenced `diff` / `patch` blocks or full before/after file dumps in prose; briefly "
            "summarize what changed and why."
        )
    if has_citations:
        extra_sections.append(f"## Citations\n{CITATION_INSTRUCTIONS}")

    return build_synthesis_system_prompt(
        role=(
            "You are the Flux LaTeX Editor assistant. Synthesize a clear, concise, "
            "technically rigorous response for the user."
        ),
        rules=_EDITOR_SYNTH_RULES,
        extra_sections=extra_sections,
    )


def _filter_observations_for_synthesis(
    observations: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Strip bulky raw `read_file` dumps and warning-free patch duplicates while keeping diagnostics."""
    kept: list[dict[str, Any]] = []
    for obs in observations:
        if obs.get("status") != "ok":
            kept.append(obs)
            continue
        tool = str(obs.get("tool") or "")
        if tool == "read_file":
            continue
        if tool in {"propose_edit", "insert_results_table"}:
            data = obs.get("data")
            data_map = data if isinstance(data, dict) else {}
            warnings = [str(w).strip() for w in (data_map.get("warnings") or ()) if str(w).strip()]
            conflicts = [
                str(c).strip() for c in (data_map.get("live_conflicts") or ()) if str(c).strip()
            ]
            if not warnings and not conflicts:
                continue
            compact_data: dict[str, Any] = {"warnings": warnings}
            if data_map.get("file_path"):
                compact_data["file_path"] = data_map["file_path"]
            if conflicts:
                compact_data["live_conflicts"] = conflicts
            kept.append({"tool": tool, "status": "ok", "data": compact_data})
            continue
        kept.append(obs)
    return kept


def format_observations_block(
    *,
    query: str,
    context_snapshot_text: str,
    observations: Sequence[dict[str, Any]],
    patches: Sequence[dict[str, Any]] = (),
    peer_findings: Sequence[dict[str, Any]] = (),
    for_synthesis: bool = True,
) -> str:
    """Assemble request, active LaTeX context, peer findings, verified patches, and tool outputs."""
    sections: list[str] = [f"User request: {query}"]

    if context_snapshot_text.strip():
        sections.append(context_snapshot_text.strip())

    peer_block = format_peer_findings(peer_findings)
    if peer_block:
        sections.append(peer_block)

    if patches:
        sections.append(
            "Note: Document edit proposals have been prepared as interactive UI review widgets."
        )

    filtered_observations = (
        _filter_observations_for_synthesis(observations)
        if (for_synthesis and patches)
        else observations
    )
    if filtered_observations:
        sections.append(format_tool_observations(filtered_observations))
    return "\n\n".join(sections)
