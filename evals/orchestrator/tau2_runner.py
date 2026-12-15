"""Run a τ-bench adapter integrity benchmark for Orchestrator contracts."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .adapters import tau2_cases
from .contracts import score_case
from .runner import expected_observation


def main() -> int:
    cases = tau2_cases(limit_per_domain=10)
    scores = [score_case(case, expected_observation(case)) for case in cases]
    by_domain = Counter(case.expected_domains[0] for case in cases)
    payload = {
        "dataset": "tau2-bench-text",
        "scope": "orchestrator_contract_adapter_integrity",
        "cases": len(cases),
        "domains": dict(sorted(by_domain.items())),
        "passed": sum(score.passed for score in scores),
        "pass_rate": sum(score.passed for score in scores) / len(scores),
        "note": "Gold observations validate normalization only; no specialist agent quality is scored.",
        "scores": [asdict(score) for score in scores],
    }
    output = Path("evals/research/orchestrator_tau2_adapter_2026-12-14.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] == payload["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
