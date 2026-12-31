"""Prompt builders for `library_agent` action planning and grounded synthesis."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ai.agent_runtime.workflow.synthesize import format_tool_observations
from ai.shared.prompting.composer import versioned_prompt
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)

_LIBRARY_PLANNER_ROLE = "You are a precision Flux Library specialist agent."
_LIBRARY_PLANNER_RULES: tuple[str, ...] = (
    (
        "Inspect or search with read tools (`search_items`, `compare_items`, `library_stats`, "
        "`get_item`, `audit_library`) BEFORE calling citation, organization, trash, or merge tools "
        "unless the exact target UUID already appears in Attached library items, conversation, or "
        "prior observations; use attached `item_id` values directly."
    ),
    (
        "Prefer `compare_items` in a single call when comparing, contrasting, or synthesizing "
        "`>= 3` papers, a collection, or a tag cohort instead of looping `get_item`; reserve "
        "`get_item` for deep inspection of 1-2 specific items (e.g. relations or PDF annotations)."
    ),
    (
        "Before destructive tools (`trash_items`, `merge_duplicates`) or restore (`restore_items`), "
        "resolve real titles and IDs "
        "first (and inspect `audit_library.curation_matrix` survivorship recommendations when "
        "merging duplicates) so user confirmation displays accurate titles."
    ),
    "Never invent UUIDs, counts, titles, DOIs, or BibTeX entries.",
    LANGUAGE_LOCK_RULE,
)

_LIBRARY_SYNTH_RULES: tuple[str, ...] = (
    (
        f"{GROUNDED_HONESTY_RULE} Never invent counts, publication years, DOIs, or BibTeX entries; "
        "report any `status='rejected'` or `status='error'` tool outcome explicitly."
    ),
    LANGUAGE_LOCK_RULE,
    (
        "Format lists of papers, counts, or duplicate clusters cleanly using Markdown tables when "
        f"helpful. {CLEAN_TYPOGRAPHY_RULE}"
    ),
    "Preserve formatted citations or BibTeX/RIS exports verbatim in clean lists or fenced code blocks.",
)


@versioned_prompt("agent.library.planner")
def build_planner_prompt(
    tool_catalog: str,
    *,
    step: int,
    max_steps: int,
) -> str:
    """Build strict JSON planner prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    return build_tool_planner_prompt(
        role=_LIBRARY_PLANNER_ROLE,
        tool_catalog=tool_catalog,
        rules=_LIBRARY_PLANNER_RULES,
        step=step,
        max_steps=max_steps,
    )


@versioned_prompt("agent.library.synthesis")
def build_synthesizer_prompt() -> str:
    """Build grounded response synthesis prompt from real Library tool observations."""
    return build_synthesis_system_prompt(
        role="You are the Flux Library assistant. Answer the user strictly using the tool observations below.",
        rules=_LIBRARY_SYNTH_RULES,
    )


def format_observations_block(
    *,
    query: str,
    observations: Sequence[dict[str, Any]],
    attached_items: Sequence[dict[str, Any]] = (),
    handoff_text: str = "",
) -> str:
    """Serialize attached items and compact tool observations alongside the user query."""
    sections: list[str] = [f"Current request: {query}"]
    if attached_items:
        rendered_items = json.dumps(list(attached_items), ensure_ascii=False, indent=2)
        sections.append(f"Attached library items:\n{rendered_items}")
    if handoff_text.strip():
        sections.append(handoff_text.strip())
    sections.append(format_tool_observations(observations))
    return "\n\n".join(sections)
