"""Rule pipeline for deterministic LaTeX patch validation."""

from __future__ import annotations

from collections.abc import Sequence

from ai.agents.editor.capabilities.context.syntax_rules import (
    DEFAULT_VALIDATION_RULES,
    LatexValidationRule,
    ValidationContext,
    check_brace_balance,
    check_citation_keys,
    check_display_math_delimiters,
    check_environment_balance,
    check_preamble_order,
    check_reference_labels,
    evaluate_latex_rules,
    lint_latex_syntax,
)
from ai.agents.editor.capabilities.patching.contracts import PatchValidationResult


def validate_patched_latex(
    original_content: str,
    patched_content: str,
    *,
    known_cite_keys: frozenset[str] = frozenset(),
    known_labels: frozenset[str] = frozenset(),
    rules: Sequence[LatexValidationRule] = DEFAULT_VALIDATION_RULES,
) -> PatchValidationResult:
    """Verify patched LaTeX across the composable rule pipeline without invoking any LLM."""
    errors, warnings = evaluate_latex_rules(
        original_content,
        patched_content,
        known_cite_keys=known_cite_keys,
        known_labels=known_labels,
        rules=rules,
    )
    return PatchValidationResult(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )


__all__ = [
    "DEFAULT_VALIDATION_RULES",
    "LatexValidationRule",
    "ValidationContext",
    "check_brace_balance",
    "check_citation_keys",
    "check_display_math_delimiters",
    "check_environment_balance",
    "check_preamble_order",
    "check_reference_labels",
    "lint_latex_syntax",
    "validate_patched_latex",
]
