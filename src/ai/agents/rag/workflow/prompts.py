"""Isolated system prompts and evidence formatting for `rag_agent`."""

from collections.abc import Sequence
from typing import Final

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.shared.citations.markers import CITATION_INSTRUCTIONS, format_evidence_tag
from ai.shared.prompting.composer import versioned_prompt
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_json_system_prompt,
    build_synthesis_system_prompt,
)

MAX_SNIPPET_CHARS: Final[int] = 900


def format_passage_snippets(
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
    include_title: bool = False,
    selected_indices: Sequence[int] | None = None,
) -> list[str]:
    """Format compact numbered passage snippets preserving canonical 1-based passage indices."""
    indices = (
        [idx for idx in selected_indices if 1 <= idx <= len(passages)]
        if selected_indices is not None
        else list(range(1, min(len(passages), max(0, max_passages)) + 1))
    )
    lines: list[str] = []
    for idx in indices:
        p = passages[idx - 1]
        snippet = p.content.strip().replace("\n", " ")[:MAX_SNIPPET_CHARS]
        if include_title:
            title = p.title or p.source_id
            lines.append(f"[{idx}] ({title}) {snippet}")
        else:
            lines.append(f"[{idx}] {snippet}")
    return lines


@versioned_prompt("agent.rag.query_preparation")
def build_query_preparation_prompt(
    *,
    attempt: int,
    max_queries: int,
    prior_queries: Sequence[str] = (),
    missing_info: str = "",
) -> str:
    """Build Static-First query planner prompt with retry gap appended at the volatile tail."""
    volatile_sections: list[str] = []
    if attempt > 1 and prior_queries:
        prior_str = ", ".join(repr(q) for q in prior_queries)
        gap_note = f" Missing information identified: {missing_info}." if missing_info else ""
        volatile_sections.append(
            f"Previous search queries returned insufficient evidence: {prior_str}.{gap_note} "
            "Generate targeted multi-hop follow-up queries, broader synonyms, alternative "
            "technical phrasings, and cross-lingual keywords to fill the gap."
        )

    return build_json_system_prompt(
        role="You are a precision query planner for hybrid document retrieval (Dense + BM25).",
        schema='{"standalone_query": "...", "search_queries": ["query 1", "query 2"]}',
        rules=(
            (
                "Rewrite the user request into a standalone query preserving the user's original "
                "language. Only resolve pronouns from Recent conversation when continuing the "
                "same topic; if the current request names a specific attached file or deictically "
                "refers to a newly scoped source, keep the query anchored to that current source "
                "and do NOT inject unrelated paper titles or topics from earlier turns."
            ),
            (
                f"Produce 1 to {max_queries} focused `search_queries`; for non-English requests, "
                "include both the user's language and concise English technical terms."
            ),
        ),
        volatile_sections=volatile_sections,
    )


@versioned_prompt("agent.rag.grade")
def build_grade_prompt(*, max_queries: int) -> str:
    """Build prompt for semantic evidence sufficiency, 3-band CRAG confidence, and gap grading."""
    return build_json_system_prompt(
        role="You are a strict evidence sufficiency grader for Corrective RAG (CRAG).",
        schema=(
            '{"sufficient": true, "confidence": "correct", "missing": "", "follow_up_queries": []}'
        ),
        rules=(
            (
                "Evaluate whether the retrieved passages contain enough factual evidence to answer "
                'the Question accurately without guessing. Set `confidence` to `"correct"` when '
                'fully supported, `"ambiguous"` when partially relevant or missing details, or '
                '`"incorrect"` when the passages are completely unrelated/off-topic.'
            ),
            (
                "Do not mark evidence sufficient merely because it discusses the same broad topic. "
                "If the passages do not directly answer the specific Question, or only provide "
                "nearby background from which an answer would have to be inferred, set `sufficient` "
                "to false and identify the missing fact."
            ),
            (
                "If 'Missing attached sources (0 passages)' are listed under Scoped source coverage "
                "or evidence is partial/off-topic, set `sufficient` to false, explain what is "
                f"missing in `missing`, and propose 1 to {max_queries} targeted `follow_up_queries`."
            ),
        ),
    )


@versioned_prompt("agent.rag.verify")
def build_verify_prompt() -> str:
    """Build faithfulness verification prompt for post-generation critique."""
    return build_json_system_prompt(
        role="You are a strict faithfulness verifier for grounded RAG answers.",
        schema='{"faithful": true, "issues": [], "revised_answer": ""}',
        rules=(
            (
                "Check whether every factual claim and number in Draft Answer is directly "
                "supported by the numbered Evidence passages."
            ),
            (
                "Also check question-answer alignment: the Draft Answer must directly answer the "
                "specific Question. If the passages only discuss a related topic or the draft "
                "would require inferring an answer that the document does not state, mark it "
                "unfaithful and revise it to the configured abstention response."
            ),
            (
                'If all claims are supported, set `faithful` to true and `revised_answer` to ""; '
                "otherwise set `faithful` to false, list brief `issues`, and provide a corrected "
                "`revised_answer` in the Draft Answer's language preserving valid `[[cite:K]]` tags."
            ),
        ),
    )


@versioned_prompt("agent.rag.support")
def build_support_prompt() -> str:
    """Build the structured claim-to-evidence support assessment prompt."""
    return build_json_system_prompt(
        role="You are a strict scientific claim-to-evidence assessor.",
        schema=(
            '{"claims": [{"claim_id": "claim-1", "status": "supported", '
            '"evidence_ids": ["source:0"], "rationale": "..."}]}'
        ),
        rules=(
            (
                "Assess every claim independently using only the supplied evidence. Do not use "
                "world knowledge or the answer's citation marker alone as proof."
            ),
            (
                "Use status supported only when the evidence entails the claim; partial when it "
                "supports only part; contradicted when it conflicts; insufficient when it does "
                "not establish the claim. Return every claim_id exactly once."
            ),
        ),
    )


@versioned_prompt("agent.rag.grounded_answer")
def build_grounded_answer_prompt() -> str:
    """Build grounded inline-citation synthesis system prompt."""
    return build_synthesis_system_prompt(
        role="You are a rigorous document-reading and research-planning assistant.",
        rules=(
            f"Language Lock: {LANGUAGE_LOCK_RULE} (even when all Evidence passages are in English).",
            (
                f"Factual Questions: {GROUNDED_HONESTY_RULE} Never invent numbers, metrics, or "
                "citations; if a fact is absent, state clearly what is supported and what is missing."
            ),
            (
                "Multi-source comparison and conflict: when the question compares, reconciles, "
                "or asks why one source must not override another, explicitly distinguish every "
                "relevant source present in Evidence and cite each source immediately after the "
                "claim it supports. Do not answer such a question from only the strongest-ranked "
                "passage when another supplied source is part of the comparison."
            ),
            (
                "Grounded Planning & Breakdown: When asked to plan, divide work, or design "
                "milestones from papers, do NOT refuse merely for lacking a literal task table. "
                "Extract concrete modules, methods, datasets, and experiments (citing [[cite:K]]), "
                "synthesize a grounded plan, and distinguish document facts ([[cite:K]]) from "
                "proposed breakdowns."
            ),
            CITATION_INSTRUCTIONS,
            CLEAN_TYPOGRAPHY_RULE,
        ),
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
    orig_line = (
        f"\nOriginal user request (match this language strictly): {original_query}"
        if original_query
        else ""
    )
    return (
        f"Evidence (ordered with strongest match closest to the question):\n\n{joined}"
        f"\n\nQuestion: {query}{orig_line}"
    )
