"""CLI and programmatic runner for offline regression evals with pass^k & latency telemetry."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from evals.bench.metrics import EvalSummary, TrialRecord, summarize_eval_run
from evals.regression.cases import REGRESSION_CASES, EvalCase

_EVAL_TRIAL_ERRORS = (
    AssertionError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True)
class EvalResult:
    suite: str
    name: str
    passed: bool
    latency_ms: float = 0.0
    error: str | None = None


async def run_all_evals(
    cases: tuple[EvalCase, ...] = REGRESSION_CASES,
    *,
    trials: int = 1,
) -> list[EvalResult]:
    """Execute all offline regression cases (optionally repeated `trials` times)."""
    results: list[EvalResult] = []
    for case in cases:
        case_passed = True
        case_error: str | None = None
        started = time.perf_counter()
        for _ in range(max(1, trials)):
            try:
                ok = await case.run()
                if not ok:
                    case_passed = False
            except _EVAL_TRIAL_ERRORS as exc:
                case_passed = False
                case_error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000.0 / max(1, trials)
        results.append(
            EvalResult(
                suite=case.suite,
                name=case.name,
                passed=case_passed,
                latency_ms=round(elapsed_ms, 2),
                error=case_error,
            )
        )
    return results


async def run_scientific_evals(
    cases: tuple[EvalCase, ...] = REGRESSION_CASES,
    *,
    trials: int = 1,
    k: int = 1,
) -> tuple[list[TrialRecord], EvalSummary]:
    """Execute `trials` independent runs per case and compute pass@1, pass^k, and P95 latency."""
    records: list[TrialRecord] = []
    for case in cases:
        cid = f"{case.suite}/{case.name}"
        for _ in range(max(1, trials)):
            started = time.perf_counter()
            try:
                ok = bool(await case.run())
                err = None
            except _EVAL_TRIAL_ERRORS as exc:
                ok = False
                err = f"{type(exc).__name__}: {exc}"
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            records.append(
                TrialRecord(
                    case_id=cid,
                    suite=case.suite,
                    passed=ok,
                    latency_ms=round(elapsed_ms, 2),
                    error=err,
                )
            )
    return records, summarize_eval_run(records, k=k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Flux AI offline regression evals.")
    parser.add_argument("--trials", type=int, default=1, help="Trials per case (default: 1)")
    parser.add_argument("-k", type=int, default=1, help="k for combinatorial pass^k (default: 1)")
    args = parser.parse_args(argv)

    records, summary = asyncio.run(run_scientific_evals(trials=args.trials, k=args.k))
    seen_cases: dict[str, list[TrialRecord]] = {}
    for rec in records:
        seen_cases.setdefault(rec.case_id, []).append(rec)

    passed_cases = 0
    for cid, recs in seen_cases.items():
        all_ok = all(r.passed for r in recs)
        if all_ok:
            passed_cases += 1
        tag = "PASS" if all_ok else "FAIL"
        avg_ms = sum(r.latency_ms for r in recs) / len(recs)
        err = next((r.error for r in recs if r.error), None)
        suffix = f" ({err})" if err else ""
        print(f"[{tag}] {cid} [{avg_ms:.1f}ms]{suffix}")

    print(
        f"\nOffline Regression Evals: {passed_cases}/{summary.total_cases} passed | "
        f"pass@1={summary.pass_at_1:.3f} | pass^{summary.k}={summary.pass_hat_k:.3f} | "
        f"p95={summary.p95_latency_ms:.1f}ms"
    )
    return 0 if passed_cases == summary.total_cases else 1


if __name__ == "__main__":
    _repo = Path(__file__).resolve().parents[2]
    for _p in (_repo / "src", _repo):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    raise SystemExit(main())
