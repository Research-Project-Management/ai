"""Multi-trial agent evaluation metrics (combinatorial pass^k, convex Pareto hull, failure codes)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

MastCode = Literal[
    "FM-1.1",  # Disobey Task Specification
    "FM-1.2",  # Disobey Role Specification
    "FM-1.3",  # Step Repetition
    "FM-1.4",  # Loss of Conversation History
    "FM-1.5",  # Unaware of Termination Conditions
    "FM-2.1",  # Conversation Reset
    "FM-2.2",  # Fail to Ask for Clarification
    "FM-2.3",  # Task Derailment
    "FM-2.4",  # Information Withholding
    "FM-2.5",  # Ignored Other Agent's Input
    "FM-2.6",  # Reasoning-Action Mismatch
    "FM-3.1",  # Premature Termination
    "FM-3.2",  # No or Incomplete Verification
    "FM-3.3",  # Incorrect Verification
]

MAST_CODES: tuple[MastCode, ...] = (
    "FM-1.1",
    "FM-1.2",
    "FM-1.3",
    "FM-1.4",
    "FM-1.5",
    "FM-2.1",
    "FM-2.2",
    "FM-2.3",
    "FM-2.4",
    "FM-2.5",
    "FM-2.6",
    "FM-3.1",
    "FM-3.2",
    "FM-3.3",
)


@dataclass(frozen=True)
class TrialRecord:
    """Single trial observation for one eval case."""

    case_id: str
    suite: str
    passed: bool
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    usd_cost: float = 0.0
    mast_codes: tuple[MastCode, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class ParetoPoint:
    """One agent configuration plotted in (cost, accuracy) space."""

    label: str
    cost: float
    accuracy: float


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated scientific evaluation summary across tasks and trials."""

    total_cases: int
    trials_per_case: int
    k: int
    pass_at_1: float
    pass_hat_k: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_usd_cost: float
    mast_counts: dict[str, int] = field(default_factory=dict)


def pass_hat_k(successes: int, trials: int, k: int) -> float:
    """Compute combinatorial multi-trial consistency pass^k = C(c, k) / C(n, k) in O(1)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if trials < k:
        raise ValueError(f"trials ({trials}) must be >= k ({k})")
    if successes < k:
        return 0.0
    if successes >= trials:
        return 1.0
    return math.comb(successes, k) / math.comb(trials, k)


def _cross(o: ParetoPoint, a: ParetoPoint, b: ParetoPoint) -> float:
    return (a.cost - o.cost) * (b.accuracy - o.accuracy) - (a.accuracy - o.accuracy) * (
        b.cost - o.cost
    )


def convex_pareto_frontier(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Return the upper-left convex Pareto frontier (min cost, max accuracy) in O(N log N)."""
    if not points:
        return []
    # Deduplicate same cost by keeping highest accuracy, then sort ascending by cost.
    best_by_cost: dict[float, ParetoPoint] = {}
    for pt in points:
        prev = best_by_cost.get(pt.cost)
        if prev is None or pt.accuracy > prev.accuracy:
            best_by_cost[pt.cost] = pt
    ordered = sorted(best_by_cost.values(), key=lambda p: (p.cost, -p.accuracy))

    # Keep strictly increasing accuracy (non-dominated points).
    nondominated: list[ParetoPoint] = []
    max_acc = -math.inf
    for pt in ordered:
        if pt.accuracy > max_acc:
            nondominated.append(pt)
            max_acc = pt.accuracy

    # Compute upper convex hull over (cost, accuracy) space.
    hull: list[ParetoPoint] = []
    for pt in nondominated:
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], pt) >= 0:
            hull.pop()
        hull.append(pt)
    return hull


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(pct * len(sorted_values)) - 1))
    return sorted_values[idx]


def summarize_eval_run(records: Sequence[TrialRecord], *, k: int = 1) -> EvalSummary:
    """Aggregate pass@1, pass^k, latency percentiles, token cost, and MAST failure counts."""
    if not records:
        return EvalSummary(
            total_cases=0,
            trials_per_case=0,
            k=k,
            pass_at_1=0.0,
            pass_hat_k=0.0,
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            max_latency_ms=0.0,
            total_input_tokens=0,
            total_output_tokens=0,
            total_usd_cost=0.0,
            mast_counts={},
        )

    by_case: dict[str, list[TrialRecord]] = defaultdict(list)
    latencies: list[float] = []
    mast_counter: Counter[str] = Counter()
    total_in = 0
    total_out = 0
    total_usd = 0.0

    for rec in records:
        by_case[rec.case_id].append(rec)
        latencies.append(rec.latency_ms)
        total_in += rec.input_tokens
        total_out += rec.output_tokens
        total_usd += rec.usd_cost
        if not rec.passed:
            mast_counter.update(rec.mast_codes)

    effective_k = max(1, min(k, min(len(v) for v in by_case.values())))
    pass1_scores = [sum(1 for r in recs if r.passed) / len(recs) for recs in by_case.values()]
    passk_scores = [
        pass_hat_k(sum(1 for r in recs if r.passed), len(recs), effective_k)
        for recs in by_case.values()
    ]
    latencies.sort()

    return EvalSummary(
        total_cases=len(by_case),
        trials_per_case=max(len(v) for v in by_case.values()),
        k=effective_k,
        pass_at_1=round(sum(pass1_scores) / len(pass1_scores), 4),
        pass_hat_k=round(sum(passk_scores) / len(passk_scores), 4),
        avg_latency_ms=round(sum(latencies) / len(latencies), 2),
        p50_latency_ms=round(_percentile(latencies, 0.50), 2),
        p95_latency_ms=round(_percentile(latencies, 0.95), 2),
        max_latency_ms=round(max(latencies), 2),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_usd_cost=round(total_usd, 6),
        mast_counts=dict(sorted(mast_counter.items())),
    )
