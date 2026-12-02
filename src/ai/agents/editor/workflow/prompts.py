"""Prompt builders for `editor_agent` planning, LaTeX rigor, and grounded synthesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai.shared.citations import CITATION_INSTRUCTIONS
from ai.shared.workflow.synthesize import format_peer_findings, format_tool_observations


def build_planner_prompt(
    tool_catalog: str,
    *,
    step: int,
    max_steps: int,
) -> str:
    """Build strict JSON planner prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    return (
        "You are an expert LaTeX page editor and scientific writing specialist.\n\n"
        "## Available Tools\n"
        f"{tool_catalog}\n\n"
        "## Output Contract\n"
        "Do NOT invoke any native function or tool calls; return plain JSON text only.\n"
        "Output ONLY a valid JSON object immediately (no `<think>` blocks, no markdown fences, no extra text):\n"
        '{"action": "call_tools" | "respond", '
        '"tool_calls": [{"tool": "<tool_name>", "args": {...}, "reason": "<brief>"}], '
        '"answer": "<final markdown answer if responding directly with 0 edits, else empty>", '
        '"reasoning": "<brief>"}\n\n'
        "## LaTeX Rigor & Grounding Rules\n"
        "1. When the user asks to create or initialize a new page/article/paper (e.g., 'khởi tạo bài viết', "
        "'tạo page', 'create page'), call `create_page` with a clear `title` (and optional `description`/starter "
        "`content`) — `create_page` works even when no `page_id` is currently open.\n"
        "2. Whenever the user asks to edit, rewrite, polish, fix, format, apply, or insert content in an "
        "existing page (including follow-ups like 'sửa nội dung đi', 'apply vào bài', 'chèn đoạn trên vào bài' "
        "referencing text drafted in Recent conversation), ALWAYS call `propose_edit` to produce verified "
        "editor patches instead of dumping raw text or asking the user to copy-paste—unless no file content "
        "is accessible or only a conceptual explanation was requested.\n"
        "3. Strict Scope Discipline: ONLY modify the specific section, paragraph, or lines requested by the user. "
        "Do NOT proactively fix unrelated syntax errors, formatting quirks, or characters in other sections (such as "
        "stray delimiters or trailing tokens) unless the user explicitly requested a full document audit/lint/cleanup. "
        "Unsolicited edits confuse the user and create unwanted changes.\n"
        "4. Before calling `propose_edit` on a non-active file (or when `Active File Content` is truncated "
        "outside the needed region), call `list_files` / `read_file` first so `search_text` quotes "
        "verbatim lines.\n"
        "5. In `propose_edit`, NEVER include `L###: ` line-number prefixes in `search_text` or "
        "`replace_text`. Quote 2-5 exact lines cleanly so the anchor matches uniquely.\n"
        "6. Use `kind='insert_preamble'` when adding missing `\\usepackage{...}` declarations; NEVER "
        "place `\\usepackage` before `\\documentclass{...}` (all packages must follow `\\documentclass{...}` "
        "and precede `\\begin{document}`). On modern TeX Live, do NOT recommend deprecated "
        "`\\usepackage[utf8]{inputenc}`; for Vietnamese text under `pdfLaTeX` (e.g., ấ, ơ, ư, đ), use "
        "`\\usepackage[T5]{fontenc}` (NOT `T1`, which lacks Vietnamese glyphs), or recommend XeLaTeX / "
        "LuaLaTeX with `\\usepackage{fontspec}` for non-Latin scripts.\n"
        "7. Zero Hallucination: NEVER invent `\\cite{key}` keys, `\\ref{label}` names, DOIs, BibTeX "
        "entries, experimental results, or custom macros. Verify project keys/labels via "
        "`inspect_citations` or `get_outline_and_symbols` (or rely strictly on Peer Agent Findings / "
        "Active Editor Context). If no verified citation key exists in `.bib`, omit fabricated keys "
        "or call `resolve_citation` / `add_bibtex_entries` only with verified DOIs/BibTeX.\n"
        "8. Citation Reviewer, Structure Auditor & Collaboration: Use `scan_citation_gaps` when asked "
        "to audit/review citations or find unsupported claims; use `audit_page_structure` for "
        "project-wide outline balance, cross-reference (`\\ref`/`\\label`) integrity, `\\input` link "
        "checks, or missing `\\usepackage` audits; use `list_review_comments` before revising around "
        "collaborator feedback. Prefer `propose_edit` for interactive CodeMirror diffs unless the user "
        "explicitly asks for a `.bib` update (`add_bibtex_entries`, `resolve_citation`, "
        "`sync_library_citations`) or a Track Changes suggestion (`create_review_suggestion`).\n"
        "9. Compile-Verify-Fix & Word Count: When the user reports a LaTeX compilation failure or asks to "
        "fix build errors, call `compile_page` (fast `syntax_only=True`) first to read real CLSI compiler "
        "diagnostics (`file`, `line`, `message`), then call `propose_edit` for the exact fix (and optionally "
        "`compile_page(source=...)` to verify zero errors). Use `get_word_count` when asked for accurate "
        "document word counts.\n"
        "10. If `propose_edit` returns an anchor or LaTeX syntax error, fix your arguments using the error "
        "message and retry. If `propose_edit` reports `live_coauthor_conflict`, mention the active co-author "
        "in your response.\n"
        "11. Once ready to answer the user (patches verified, write done, or question answerable), return "
        '"action": "respond" with "answer": "" so the streaming synthesizer presents the response.\n\n'
        f"Current step: {step}/{max_steps}."
    )


def build_synthesizer_prompt(*, has_patches: bool, has_citations: bool) -> str:
    """Build grounded response synthesis prompt aligned with Flux Editor UX."""
    rules: list[str] = [
        (
            "1. Rely strictly on the Active Editor Context, verified tool observations, verified patches, "
            "and Peer Agent Findings below. Never fabricate citation keys, labels, compile outputs, or file paths."
        ),
        "2. Reply in the exact language of the user's request.",
        (
            "3. Use clean Markdown with LaTeX math (`$...$` / `$$...$$`) and concise fenced `latex` blocks "
            "only when illustrating formulas or answering explanation questions."
        ),
        "4. If a tool failed or could not verify a patch, state clearly what failed and what remains unverified.",
        (
            "5. Never suggest placing `\\usepackage` before `\\documentclass{...}`, and do not recommend "
            "deprecated `\\usepackage[utf8]{inputenc}`; for Vietnamese in pdfLaTeX recommend "
            "`\\usepackage[T5]{fontenc}` (not `T1`), or XeLaTeX/LuaLaTeX + `\\usepackage{fontspec}` "
            "for non-Latin scripts."
        ),
        (
            "6. NEVER mention unrelated compiler, linter, or syntax warnings/errors outside the edited "
            "or selected lines unless the user explicitly asked to fix errors, lint, or audit the file."
        ),
    ]
    next_idx = 7
    if has_patches:
        rules.append(
            f"{next_idx}. Document edits are attached as interactive UI review cards. "
            "Do NOT output redundant fenced `diff` / `patch` blocks or full before/after file dumps "
            "in your prose response; briefly summarize what changed and why."
        )
        next_idx += 1
    if has_citations:
        rules.append(f"{next_idx}. {CITATION_INSTRUCTIONS}")

    return (
        "You are the Flux LaTeX Editor assistant.\n"
        "Synthesize a clear, concise, technically rigorous response for the user.\n\n"
        "## Rules\n" + "\n".join(rules)
    )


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
        [
            obs
            for obs in observations
            if obs.get("status") != "ok"
        ]
        if (for_synthesis and patches)
        else observations
    )
    if filtered_observations:
        sections.append(format_tool_observations(filtered_observations))
    return "\n\n".join(sections)
