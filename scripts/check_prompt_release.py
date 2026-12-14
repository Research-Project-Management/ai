"""Release gate for the deterministic Flux direct-prompt contract suite."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _path in (_REPO / "src", _REPO):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def main() -> int:
    from evals.prompt.evaluator import evaluate_cases, load_cases

    cases = load_cases()
    results = evaluate_cases(cases)
    critical_failures = [
        result.case_id
        for case, result in zip(cases, results, strict=True)
        if not result.passed and case.severity == "critical"
    ]
    failures = [result.case_id for result in results if not result.passed]
    if failures:
        print(f"[FAIL] prompt contract {len(cases) - len(failures)}/{len(cases)}")
        print(f"Failures: {', '.join(failures)}")
        if critical_failures:
            print(f"Critical failures: {', '.join(critical_failures)}")
        return 1
    print(f"[PASS] prompt contract {len(results)}/{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
