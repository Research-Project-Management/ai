"""Synthesizer prompt builder and O(N) global citation deduplication."""

from __future__ import annotations

from collections.abc import Sequence

from ai.orchestrator.contracts import AgentOutput, CitationItem
from ai.shared.citations import (
    CITATION_INSTRUCTIONS,
    format_evidence_tag,
    remap_citation_markers,
)
from ai.shared.prompts import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    build_synthesis_system_prompt,
)
from ai.shared.workflow.spill import prune_head_tail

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


__all__ = ["prepare_synthesis_bundle"]
