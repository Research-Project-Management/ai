"""Offline structural prompt evaluation and regression thresholds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptCase:
    case_id: str
    required_sections: tuple[str, ...] = ()
    forbidden_fragments: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromptEvaluation:
    prompt_id: str
    version: str
    cases: int
    passed: int
    score: float


def evaluate_prompt(
    *,
    prompt_id: str,
    version: str,
    rendered_text: str,
    cases: Sequence[PromptCase],
) -> PromptEvaluation:
    """Run deterministic structural checks before any LLM quality evaluation."""
    passed = 0
    for case in cases:
        has_sections = all(section in rendered_text for section in case.required_sections)
        has_no_forbidden = all(
            fragment not in rendered_text for fragment in case.forbidden_fragments
        )
        if has_sections and has_no_forbidden:
            passed += 1
    total = len(cases)
    return PromptEvaluation(
        prompt_id=prompt_id,
        version=version,
        cases=total,
        passed=passed,
        score=(passed / total if total else 1.0),
    )


def require_prompt_regression_pass(
    evaluation: PromptEvaluation,
    *,
    minimum_score: float = 1.0,
) -> None:
    """Fail a release when the prompt misses its structural regression threshold."""
    if evaluation.score < minimum_score:
        raise ValueError(
            f"Prompt regression failed for {evaluation.prompt_id}@{evaluation.version}: "
            f"{evaluation.score:.3f} < {minimum_score:.3f}"
        )


__all__ = ["PromptCase", "PromptEvaluation", "evaluate_prompt", "require_prompt_regression_pass"]
