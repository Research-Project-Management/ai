"""Fail-closed readiness gate for reviewed Web Search benchmark evidence."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_SLICES = frozenset(
    {"factual", "scholarly", "multi_source", "no_answer", "conflict", "security"}
)


@dataclass(frozen=True)
class ReadinessResult:
    passed: bool
    reasons: tuple[str, ...]


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def check_benchmark(
    dataset_path: Path,
    *,
    min_cases: int = 30,
    min_latency_samples: int = 100,
) -> ReadinessResult:
    """Validate benchmark evidence prerequisites without running a model call."""
    reasons: list[str] = []
    try:
        dataset = _load(dataset_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return ReadinessResult(False, (f"dataset_unreadable:{exc}",))

    if dataset.get("status") == "draft":
        reasons.append("dataset_not_reviewed")
    elif dataset.get("status") not in {"reviewed", "validated"}:
        reasons.append("dataset_not_validated")
    cases = dataset.get("cases")
    case_count = len(cases) if isinstance(cases, list) else cases if isinstance(cases, int) else 0
    if case_count < min_cases:
        reasons.append(f"cases<{min_cases}")
    elif isinstance(cases, list):
        slices = {str(case.get("slice")) for case in cases if isinstance(case, dict)}
        missing = sorted(REQUIRED_SLICES - slices)
        if missing:
            reasons.append("missing_slices:" + ",".join(missing))
    elif not dataset.get("simulation_artifact"):
        reasons.append("simulation_artifact_missing")

    slo = dataset.get("slo")
    if not isinstance(slo, dict):
        reasons.append("slo_missing")
    else:
        for key in ("max_error_rate", "max_p95_latency_ms", "max_cost_usd"):
            if not isinstance(slo.get(key), int | float) or float(slo[key]) <= 0:
                reasons.append(f"slo_invalid:{key}")

    evidence = dataset.get("load_evidence")
    samples = evidence.get("latency_samples") if isinstance(evidence, dict) else None
    if not isinstance(samples, int) or samples < min_latency_samples:
        reasons.append(f"latency_samples<{min_latency_samples}")

    return ReadinessResult(not reasons, tuple(reasons))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Web Search benchmark readiness prerequisites")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/web_search/benchmark_manifest.json"),
    )
    args = parser.parse_args()
    result = check_benchmark(args.dataset)
    if result.passed:
        print("PASS web-search benchmark preflight")
        return 0
    print("BLOCKED web-search benchmark preflight")
    for reason in result.reasons:
        print(f"- {reason}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
