"""Prompt builders for air-gapped query planning and IPI-hardened synthesis."""

from collections.abc import Sequence
from datetime import UTC, datetime

from ai.agents.web_search.capabilities.ranking.contracts import (
    BlockedSourceReport,
    RankedWebEvidence,
)
from ai.shared.citations.markers import CITATION_INSTRUCTIONS, format_evidence_tag
from ai.shared.prompting.composer import versioned_prompt
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    UNTRUSTED_WEB_RULE,
    build_json_system_prompt,
    build_synthesis_system_prompt,
)


@versioned_prompt("agent.web_search.planner")
def build_search_planner_prompt(
    *,
    round_index: int,
    max_sub_queries: int,
    has_seed_urls: bool,
    prior_queries: Sequence[str],
    mode_override: str | None = None,
    missing_info: str = "",
    current_date: str | None = None,
) -> str:
    """Build strict JSON planner prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    resolved_date = (current_date or "").strip() or datetime.now(UTC).date().isoformat()
    volatile_sections: list[str] = [
        (
            f"Current date: {resolved_date}. For queries asking about recent, latest, or current "
            f"events/releases, include the current year ({resolved_date[:4]}) or recency cues in "
            "`sub_queries`."
        )
    ]
    if has_seed_urls:
        volatile_sections.append(
            "Seed URLs: User supplied explicit URLs or identifiers; use `direct_url` only if "
            "reading those links directly suffices."
        )
    if mode_override:
        volatile_sections.append(f"Mode Override: Mode is pinned to `{mode_override}` by caller.")
    if round_index > 1 and (prior_queries or missing_info.strip()):
        gap_clause = (
            f" Missing information to fill: {missing_info.strip()}." if missing_info.strip() else ""
        )
        volatile_sections.append(
            f"Round {round_index} iterative deepening: earlier queries ({', '.join(prior_queries)}) "
            f"yielded insufficient evidence.{gap_clause} Generate broader synonyms or complementary angles."
        )

    return build_json_system_prompt(
        role="You are an external search planner for a scientific research assistant.",
        schema='{"standalone_query": "...", "mode": "direct_url|scholar|web|hybrid", "sub_queries": ["..."]}',
        rules=(
            (
                "Air-Gap Privacy: Emit ONLY short public keywords, technical terms, or paper "
                "identifiers; NEVER leak private workspace text or confidential sentences."
            ),
            f"Generate 1 to {max_sub_queries} concise `sub_queries`.",
            (
                "Keep `standalone_query` in the user's original language (preserving conciseness or "
                "formatting instructions). For `scholar` mode or international technical docs, write "
                "`sub_queries` in concise English keywords (arXiv, OpenAlex, Crossref); for `web` "
                "mode queries targeting region-specific or non-English entities, preserve the "
                "user's original language in `sub_queries`."
            ),
            (
                "Mode Selection: `direct_url` ONLY if explicit user URLs suffice without broader "
                "discovery; `scholar` for peer-reviewed papers/DOIs/surveys; `web` for docs/code/"
                "events/benchmarks; `hybrid` when both help."
            ),
        ),
        volatile_sections=volatile_sections,
    )


@versioned_prompt("agent.web_search.coverage")
def build_coverage_prompt(*, max_queries: int) -> str:
    """Build IPI-hardened strict JSON prompt for semantic web evidence coverage grading."""
    return build_json_system_prompt(
        role="You are a strict web evidence coverage grader.",
        schema='{"sufficient": true, "missing": "", "follow_up_queries": []}',
        rules=(
            UNTRUSTED_WEB_RULE,
            (
                "Check whether the fetched web snippets contain enough verified facts to answer "
                "the Question accurately (not just paywalls, homepages, or navigation menus)."
            ),
            (
                f"If key facts are missing, set `sufficient` to false, describe what is missing in "
                f"`missing`, and propose 1 to {max_queries} targeted `follow_up_queries`."
            ),
        ),
    )


@versioned_prompt("agent.web_search.synthesis")
def build_web_synthesis_prompt(
    *,
    has_blocked_sources: bool = False,
    has_partial_coverage: bool = False,
    current_date: str | None = None,
) -> str:
    """Build Static-First synthesis prompt enforcing inline citations and `<untrusted_web_content>`."""
    resolved_date = (current_date or "").strip() or datetime.now(UTC).date().isoformat()
    extra_sections: list[str] = [
        (
            f"## Temporal Reference\nCurrent date: {resolved_date}. Prioritize the most recent "
            "verified facts from retrieved sources when answering time-sensitive questions."
        )
    ]
    if has_blocked_sources:
        extra_sections.append(
            "## Inaccessible Sources\n"
            "Some URLs listed under 'Inaccessible / blocked URLs' could not be read; briefly note "
            "which URLs were inaccessible without guessing their contents."
        )
    if has_partial_coverage:
        extra_sections.append(
            "## Partial Coverage Caveat\n"
            "Some requested sub-topics or metrics could not be fully verified (see 'Unverified / "
            "missing aspects' below). Synthesize a thorough, cited answer from the retrieved "
            "sources first, and explicitly state which specific aspects remain unverified."
        )

    return build_synthesis_system_prompt(
        role="You are a concise scientific research assistant synthesizing retrieved web and scholarly sources.",
        rules_heading="Security & Academic Integrity Rules",
        rules=(
            UNTRUSTED_WEB_RULE,
            (
                f"{GROUNDED_HONESTY_RULE} Never invent DOIs, arXiv IDs, authors, publication "
                "years, or URLs not stated in the numbered retrieved sources below."
            ),
            CITATION_INSTRUCTIONS,
            (
                "Write naturally and directly without calling results 'sources you provided', "
                "exposing internal metadata labels (OA/unblocked flags), or adding boilerplate "
                f"follow-up offers. {CLEAN_TYPOGRAPHY_RULE}"
            ),
            LANGUAGE_LOCK_RULE,
        ),
        extra_sections=extra_sections,
    )


def format_web_evidence_block(
    *,
    query: str,
    repacked: Sequence[RankedWebEvidence],
    ranked_desc: Sequence[RankedWebEvidence],
    blocked_sources: Sequence[BlockedSourceReport] = (),
    missing_info: str = "",
) -> str:
    """Format Reverse-Repacked external evidence with stable `[cite:K]` citation numbering."""
    rank_index_by_key: dict[str, int] = {}
    for idx, item in enumerate(ranked_desc, start=1):
        rank_index_by_key.setdefault(item.source_id, idx)

    sections: list[str] = []
    for item in repacked:
        ref_num = rank_index_by_key.get(item.source_id, 1)
        meta_parts = [f"url={item.url}"]
        if item.doi:
            meta_parts.append(f"doi={item.doi}")
        if item.arxiv_id:
            meta_parts.append(f"arxiv={item.arxiv_id}")
        if item.authors:
            meta_parts.append(f"authors={', '.join(item.authors[:4])}")
        if item.published_year is not None:
            meta_parts.append(f"year={item.published_year}")

        body = item.content or item.snippet
        sections.append(
            f"{format_evidence_tag(ref_num)} {item.title} ({', '.join(meta_parts)})\n{body}"
        )

    blocked_note = ""
    if blocked_sources:
        lines = [
            f"- {b.url} (reason={b.reason}" + (f", doi={b.doi}" if b.doi else "") + ")"
            for b in blocked_sources
        ]
        blocked_note = (
            "Inaccessible / blocked URLs (do NOT cite content from these):\n"
            + "\n".join(lines)
            + "\n\n"
        )

    missing_note = (
        f"Unverified / missing aspects (state this caveat honestly; do NOT guess): "
        f"{missing_info.strip()}\n\n"
        if missing_info.strip()
        else ""
    )
    evidence_text = "\n\n".join(sections)
    return f"External Sources:\n{evidence_text}\n\n{blocked_note}{missing_note}Question: {query}"
