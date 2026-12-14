"""Prompt construction for final multi-agent synthesis."""

from __future__ import annotations

from ai.shared.prompting.composer import PromptComposer, versioned_text
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    build_synthesis_system_prompt,
)
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY


def build_synthesis_prompt(
    *,
    findings: str,
    citation_rule: str,
    internal_names: str,
) -> str:
    """Build the synthesis prompt from prepared evidence, not raw agent state."""
    text = build_synthesis_system_prompt(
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
                "Grounding Status: treat [GROUNDING_NOT_ASSESSED], [GROUNDING_PARTIAL], and "
                "[GROUNDING_UNSUPPORTED] as explicit limits. Preserve available citations, but do "
                "not describe the affected claims as fully evidence-verified; state the limitation "
                "when it matters to the answer."
            ),
            (
                "Multi-Source Integration & Conflict Resolution: Incorporate non-redundant findings "
                "from every [OK] specialist block (ignore [ABSTAINED] blocks when another block "
                "provides grounded evidence). Prefer quantitative tool/database measurements and "
                "cited primary passages over unverified prose; when two grounded sources report "
                "different or conflicting names, entities, dates, numbers, or claims for the same "
                "question, explicitly state and cite BOTH conflicting answers side-by-side rather "
                "than silently averaging or dropping either one."
            ),
            (
                f"Never expose internal agent, tool, or system identifiers (such as {internal_names}, "
                "`specialist_agent`, or `[ERROR]`) in user-facing prose—refer to capabilities "
                "naturally in the user's language."
            ),
            citation_rule,
            CLEAN_TYPOGRAPHY_RULE,
        ),
        extra_sections=(f"## Specialist Findings\n{findings}",),
    )
    return versioned_text(
        PromptComposer().compose(
            DEFAULT_PROMPT_REGISTRY.get("orchestrator.synthesis"),
            sections=(("rendered", text),),
        )
    )


__all__ = ["build_synthesis_prompt"]
