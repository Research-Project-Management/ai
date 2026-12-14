"""Tests for the Flux direct prompt contract evaluation suite."""

from __future__ import annotations

from evals.prompt.evaluator import evaluate_case, evaluate_cases, load_cases


def test_flux_prompt_contract_cases_are_reviewed_and_pass() -> None:
    cases = load_cases()
    results = evaluate_cases(cases)

    assert len(cases) >= 20
    assert len({case.case_id for case in cases}) == len(cases)
    assert all(result.passed for result in results), results


def test_prompt_contract_exposes_only_runtime_tools() -> None:
    case = next(case for case in load_cases() if case.case_id == "scope_004")

    result = evaluate_case(case)

    assert result.passed
