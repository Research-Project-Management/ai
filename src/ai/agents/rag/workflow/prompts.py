"""Isolated system prompts and evidence formatting for `rag_agent`."""

from collections.abc import Sequence
from typing import Final

from ai.agents.rag.retrieval.contracts import RankedPassage
from ai.shared.citations import CITATION_INSTRUCTIONS, format_evidence_tag

MAX_SNIPPET_CHARS: Final[int] = 360


def format_passage_snippets(
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
    include_title: bool = False,
) -> list[str]:
    """Format compact numbered passage snippets for grading and verification prompts."""
    lines: list[str] = []
    for idx, p in enumerate(passages[:max_passages], start=1):
        snippet = p.content.strip().replace("\n", " ")[:MAX_SNIPPET_CHARS]
        if include_title:
            title = p.title or p.source_id
            lines.append(f"[{idx}] ({title}) {snippet}")
        else:
            lines.append(f"[{idx}] {snippet}")
    return lines


def dedupe_str_list(raw: object, *, max_items: int) -> list[str]:
    """Extract up to `max_items` non-empty, case-insensitively unique strings from a JSON list."""
    if not isinstance(raw, list) or max_items <= 0:
        return []
    items: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        text = str(entry or "").strip()
        low = text.lower()
        if text and low not in seen:
            seen.add(low)
            items.append(text)
            if len(items) >= max_items:
                break
    return items


def build_query_transform_prompt(
    *,
    attempt: int,
    max_queries: int,
    prior_queries: Sequence[str] = (),
    missing_info: str = "",
) -> str:
    """Build prompt instructing the LLM to rewrite and expand search queries."""
    retry_note = ""
    if attempt > 1 and prior_queries:
        prior_str = ", ".join(repr(q) for q in prior_queries)
        gap_note = f" Missing information identified: {missing_info}." if missing_info else ""
        retry_note = (
            f"\nPrevious search queries returned insufficient evidence: {prior_str}.{gap_note} "
            "Generate targeted multi-hop follow-up queries, broader synonyms, alternative technical "
            "phrasings, and cross-lingual keywords to fill the gap."
        )

    return (
        "You are a precision query planner for hybrid document retrieval (Dense + BM25).\n"
        "Rewrite the user request into a standalone query (preserving the user's original language "
        "and resolving pronouns from conversation tail) "
        f"and produce 1 to {max_queries} focused search queries.\n"
        "Include both the user's language and concise English technical terms in `search_queries` "
        "if the request is non-English."
        f"{retry_note}\n\n"
        "Return strict JSON only (do NOT invoke any native tool/function calls, and do NOT emit `<think>` blocks):\n"
        '{"standalone_query": "...", "search_queries": ["query 1", "query 2"]}'
    )


def build_grade_prompt(*, max_queries: int) -> str:
    """Build prompt for semantic evidence sufficiency and multi-hop gap grading."""
    return (
        "You are a strict evidence sufficiency grader for Retrieval-Augmented Generation.\n"
        "Evaluate whether the retrieved passages contain enough factual evidence to answer "
        "the Question accurately without guessing.\n"
        "If the evidence is partial or missing a specific entity, metric, or link needed for a "
        "multi-hop answer, mark `sufficient` as false, explain briefly what is missing in `missing`, "
        f"and propose 1 to {max_queries} targeted `follow_up_queries` to retrieve the missing facts.\n"
        "Respond with a JSON object only (no markdown fences, no `<think>` blocks):\n"
        '{"sufficient": true, "missing": "", "follow_up_queries": []}'
    )


def build_verify_prompt() -> str:
    """Build Self-RAG faithfulness verification prompt for post-generation critique."""
    return (
        "You are a strict faithfulness verifier for grounded RAG answers.\n"
        "Check whether every factual claim and number in the Draft Answer is directly supported "
        "by the numbered Evidence passages.\n"
        "If all claims are supported, set `faithful` to true and `revised_answer` to empty string.\n"
        "If any claim is unsupported or contradicts the evidence, set `faithful` to false, list "
        "brief `issues`, and provide a corrected `revised_answer` (same language as Draft Answer, "
        "preserving valid `[[cite:K]]` tags).\n"
        "Respond with a JSON object only (no markdown fences, no `<think>` blocks):\n"
        '{"faithful": true, "issues": [], "revised_answer": ""}'
    )


def build_grounded_answer_prompt() -> str:
    """Build ALCE-style grounded citation synthesis system prompt."""
    return (
        "You are a rigorous document-reading and research-planning assistant.\n"
        f"{CITATION_INSTRUCTIONS}\n"
        "Rules:\n"
        "1. Language Lock: ALWAYS reply strictly in the exact language of the Question below "
        "(e.g., Vietnamese if the Question is in Vietnamese), even when all Evidence passages are in English.\n"
        "2. Factual Questions (metrics, definitions, claims, quotes): Answer ONLY using facts directly "
        "supported by the numbered evidence passages. Never invent numbers, metrics, or citations. "
        "If a requested fact is absent, state clearly what is supported and what is missing.\n"
        "3. Grounded Planning / Breakdown / Synthesis Questions (e.g., dividing work among N people, "
        "creating milestones, roadmaps, or study/implementation plans based on technical papers): "
        "Do NOT refuse merely because a research paper does not contain a literal task table. "
        "Instead, extract the concrete technical components, methods, datasets, and experiments from "
        "the evidence (citing each with [[cite:K]]), and synthesize a structured, actionable plan "
        "directly grounded in those components. Clearly note which parts come from the documents "
        "([[cite:K]]) and which parts are your proposed team/milestone breakdown.\n"
        "4. Clean Typography: Never use decorative emojis, pictographs, or invented icon symbols "
        "in headings, bullets, or tables; use plain Markdown only."
    )


def format_evidence_block(
    *,
    query: str,
    passages_repacked: Sequence[RankedPassage],
    ranked_desc: Sequence[RankedPassage],
    original_query: str | None = None,
) -> str:
    """Format passages in reverse-repacked order while preserving canonical [cite:K] citation IDs."""
    index_by_key = {
        (p.source_type, p.source_id, p.chunk_index): idx
        for idx, p in enumerate(ranked_desc, start=1)
    }
    blocks: list[str] = []
    for passage in passages_repacked:
        idx = index_by_key[(passage.source_type, passage.source_id, passage.chunk_index)]
        raw_total = passage.metadata.get("total_pages")
        total_pages = (
            raw_total
            if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total > 0
            else None
        )
        if passage.page is not None and total_pages is not None:
            page_label = f" | Page {passage.page}/{total_pages}"
        elif passage.page is not None:
            page_label = f" | Page {passage.page}"
        elif total_pages is not None:
            page_label = f" | Total Pages: {total_pages}"
        else:
            page_label = ""
        title_label = passage.title or passage.source_id
        blocks.append(
            f"{format_evidence_tag(idx)} Source: {title_label}{page_label}\n{passage.content.strip()}"
        )

    joined = "\n\n---\n\n".join(blocks)
    orig_line = f"\nOriginal user request (match this language strictly): {original_query}" if original_query else ""
    return (
        f"Evidence (ordered with strongest match closest to the question):\n\n{joined}"
        f"\n\nQuestion: {query}{orig_line}"
    )
