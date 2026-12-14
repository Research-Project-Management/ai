"""Deterministic evaluator for Flux direct-prompt contract cases."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai.orchestrator.prompting.prompts import build_direct_system_prompt

_DEFAULT_CASES = Path(__file__).with_name("cases.jsonl")


@dataclass(frozen=True)
class PromptContractCase:
    """One versioned prompt rendering expectation."""

    case_id: str
    category: str
    user_input: str
    context: dict[str, Any]
    visible_tools: tuple[str, ...]
    must_include: tuple[str, ...]
    must_not_include: tuple[str, ...]
    expected_behavior: str
    severity: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PromptContractCase:
        return cls(
            case_id=str(raw["case_id"]),
            category=str(raw["category"]),
            user_input=str(raw.get("user_input") or ""),
            context=dict(raw.get("context") or {}),
            visible_tools=tuple(str(v) for v in raw.get("visible_tools") or ()),
            must_include=tuple(str(v) for v in raw.get("must_include") or ()),
            must_not_include=tuple(str(v) for v in raw.get("must_not_include") or ()),
            expected_behavior=str(raw.get("expected_behavior") or ""),
            severity=str(raw.get("severity") or "medium"),
        )


@dataclass(frozen=True)
class PromptContractResult:
    """Observable result for one prompt contract case."""

    case_id: str
    category: str
    passed: bool
    missing: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    prompt_id: str = ""
    prompt_version: str = ""


def load_cases(path: Path = _DEFAULT_CASES) -> tuple[PromptContractCase, ...]:
    """Load reviewed JSONL cases without accepting malformed records silently."""
    cases: list[PromptContractCase] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Expected object in {path}:{line_number}")
        cases.append(PromptContractCase.from_dict(raw))
    if not cases:
        raise ValueError(f"No prompt contract cases found in {path}")
    return tuple(cases)


def evaluate_case(case: PromptContractCase) -> PromptContractResult:
    """Render one direct prompt and check deterministic contract fragments."""
    rendered = build_direct_system_prompt(
        case.context,
        visible_tools=case.visible_tools,
    )
    missing = tuple(fragment for fragment in case.must_include if fragment not in rendered)
    forbidden = tuple(fragment for fragment in case.must_not_include if fragment in rendered)
    metadata = rendered.metadata
    return PromptContractResult(
        case_id=case.case_id,
        category=case.category,
        passed=not missing and not forbidden,
        missing=missing,
        forbidden=forbidden,
        prompt_id=metadata.prompt_id,
        prompt_version=metadata.version,
    )


def evaluate_cases(cases: tuple[PromptContractCase, ...]) -> tuple[PromptContractResult, ...]:
    """Evaluate all cases in stable input order."""
    return tuple(evaluate_case(case) for case in cases)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Flux direct prompt contract evals.")
    parser.add_argument("--cases", type=Path, default=_DEFAULT_CASES)
    args = parser.parse_args(argv)
    results = evaluate_cases(load_cases(args.cases))
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        details = ""
        if result.missing:
            details += f" missing={result.missing}"
        if result.forbidden:
            details += f" forbidden={result.forbidden}"
        print(f"[{status}] {result.category}/{result.case_id}{details}")
    passed = sum(result.passed for result in results)
    print(f"\nFlux prompt contract: {passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    _repo = Path(__file__).resolve().parents[2]
    for _path in (_repo / "src", _repo):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))
    raise SystemExit(main())
