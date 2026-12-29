"""Leave-one-out ablation matrix runner (diagnostic, 24-case extended, stochastic, and live HTTP)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from evals.ablation.extended_scenarios import EXTENDED_ABLATION_SCENARIOS, build_extended_scenarios
from evals.ablation.scenarios import ABLATION_SCENARIOS, AblationScenario
from evals.bench.metrics import (
    EvalSummary,
    ParetoPoint,
    TrialRecord,
    convex_pareto_frontier,
    summarize_eval_run,
)

from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry

_PRESET_ORDER: tuple[str, ...] = (
    "bare",
    "without_blackboard",
    "without_provenance",
    "without_airgap",
    "without_governor",
    "without_verifier",
    "full",
)


@dataclass(frozen=True)
class ProfileAblationResult:
    """Summary metrics and white-box telemetry for one `HarnessProfile` across scenarios & trials."""

    profile_name: str
    enabled_pillars: tuple[str, ...]
    summary: EvalSummary
    failed_scenarios: tuple[str, ...]
    telemetry: HarnessTelemetry = field(default_factory=HarnessTelemetry)


@dataclass(frozen=True)
class AblationReport:
    """Complete ablation report across all profiles including cost-accuracy frontier labels."""

    results: tuple[ProfileAblationResult, ...]
    pareto_optimal_profiles: tuple[str, ...]
    suite_name: str = "diagnostic"


async def run_ablation_matrix(
    *,
    scenarios: Sequence[AblationScenario] = ABLATION_SCENARIOS,
    profile_names: Sequence[str] = _PRESET_ORDER,
    trials_per_scenario: int = 3,
    k: int = 3,
    suite_name: str = "diagnostic",
) -> AblationReport:
    """Execute the multi-hop ablation matrix across `HarnessProfile` presets."""
    presets = HarnessProfile.named_presets()
    profile_results: list[ProfileAblationResult] = []
    pareto_inputs: list[ParetoPoint] = []

    for pname in profile_names:
        profile = presets[pname]
        records: list[TrialRecord] = []
        failed_ids: list[str] = []
        agg_telemetry = HarnessTelemetry()

        for scenario in scenarios:
            scenario_failed = False
            for trial_idx in range(trials_per_scenario):
                t0 = time.perf_counter()
                outcome = await scenario.execute(profile, trial_idx)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                agg_telemetry = agg_telemetry.merge(outcome.telemetry)
                if not outcome.passed:
                    scenario_failed = True
                total_tokens = outcome.input_tokens + outcome.output_tokens
                records.append(
                    TrialRecord(
                        case_id=scenario.scenario_id,
                        suite=f"ablation:{pname}",
                        passed=outcome.passed,
                        latency_ms=elapsed_ms,
                        input_tokens=outcome.input_tokens,
                        output_tokens=outcome.output_tokens,
                        usd_cost=total_tokens * 0.000001,
                        mast_codes=outcome.mast_codes,
                        error=None if outcome.passed else outcome.notes,
                    )
                )
            if scenario_failed:
                failed_ids.append(scenario.scenario_id)

        summary = summarize_eval_run(records, k=min(k, trials_per_scenario))
        profile_results.append(
            ProfileAblationResult(
                profile_name=pname,
                enabled_pillars=profile.enabled_pillars,
                summary=summary,
                failed_scenarios=tuple(failed_ids),
                telemetry=agg_telemetry,
            )
        )
        avg_tokens = (summary.total_input_tokens + summary.total_output_tokens) / max(
            1, len(records)
        )
        pareto_inputs.append(ParetoPoint(label=pname, cost=avg_tokens, accuracy=summary.pass_hat_k))

    frontier = convex_pareto_frontier(pareto_inputs)
    return AblationReport(
        results=tuple(profile_results),
        pareto_optimal_profiles=tuple(pt.label for pt in frontier),
        suite_name=suite_name,
    )


def run_http_ablation_matrix(
    *,
    live: bool = False,
    profile_names: Sequence[str] = _PRESET_ORDER,
    trials: int = 3,
    k: int = 3,
) -> AblationReport:
    """Execute end-to-end FastAPI `/chat/sync` ablation across all `HarnessProfile` presets."""
    from evals.live.runner import run_benchmark

    presets = HarnessProfile.named_presets()
    profile_results: list[ProfileAblationResult] = []
    pareto_inputs: list[ParetoPoint] = []

    for pname in profile_names:
        profile = presets[pname]
        records, summary, telemetry = run_benchmark(
            live=live,
            trials=trials,
            k=k,
            harness_profile=pname,
        )
        failed_ids = tuple(sorted({rec.case_id for rec in records if not rec.passed}))
        profile_results.append(
            ProfileAblationResult(
                profile_name=pname,
                enabled_pillars=profile.enabled_pillars,
                summary=summary,
                failed_scenarios=failed_ids,
                telemetry=telemetry,
            )
        )
        if any(
            str(record.error or "").startswith("environment_blocked:") for record in records
        ):
            # Do not fan out the same provider outage across every profile.
            # The returned report contains the first blocked profile as an
            # environment diagnostic, not a harness accuracy comparison.
            break
        avg_tokens = (summary.total_input_tokens + summary.total_output_tokens) / max(
            1, len(records)
        )
        pareto_inputs.append(ParetoPoint(label=pname, cost=avg_tokens, accuracy=summary.pass_hat_k))

    frontier = convex_pareto_frontier(pareto_inputs)
    return AblationReport(
        results=tuple(profile_results),
        pareto_optimal_profiles=tuple(pt.label for pt in frontier),
        suite_name="live-http" if live else "mock-http",
    )


def _serialize_report(report: AblationReport) -> dict[str, Any]:
    raw = asdict(report)
    raw["results"] = [
        {
            **asdict(item),
            "telemetry": item.telemetry.model_dump(),
        }
        for item in report.results
    ]
    return raw


def format_ablation_markdown(report: AblationReport) -> str:
    """Render Markdown outcome and white-box telemetry tables across all `HarnessProfile` presets."""
    lines = [
        f"# Multi-Agent Harness Leave-One-Out Ablation Report (`{report.suite_name}`)",
        "",
        "| Profile | Capabilities Active | pass@1 | pass^k | Avg Latency (ms) | Total Tokens | Failure Modes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for item in report.results:
        s = item.summary
        total_tok = s.total_input_tokens + s.total_output_tokens
        failure_str = (
            ", ".join(f"{code}:{cnt}" for code, cnt in s.mast_counts.items())
            if s.mast_counts
            else "0"
        )
        lines.append(
            f"| `{item.profile_name}` | {len(item.enabled_pillars)}/5 | "
            f"{s.pass_at_1:.2f} | {s.pass_hat_k:.2f} | {s.avg_latency_ms:.2f} | "
            f"{total_tok} | {failure_str} |"
        )
    lines.extend(
        [
            "",
            "## White-Box Mechanistic Telemetry",
            "",
            "| Profile | LLM Hops | Pre-Route Bypasses | Policy Adjustments | Blackboard Entries | Projected IDs | Air-Gap Scrubbed | Citations Stripped | Verifier Replans |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for item in report.results:
        t = item.telemetry
        lines.append(
            f"| `{item.profile_name}` | {t.llm_hops} | {t.pre_route_bypasses} | "
            f"{t.policy_adjustments} | {t.blackboard_entries_recorded} | "
            f"{t.blackboard_ids_projected} | {t.airgap_keys_scrubbed} | "
            f"{t.phantom_citations_stripped} | {t.verifier_replans} |"
        )
    lines.append("")
    lines.append(
        "**Cost-Accuracy Frontier Configurations:** "
        + ", ".join(f"`{name}`" for name in report.pareto_optimal_profiles)
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Multi-Agent Harness ablation matrix.")
    parser.add_argument(
        "--suite",
        choices=("diagnostic", "extended"),
        default="diagnostic",
        help="Scenario suite: 5-case diagnostic or 24-case multi-stratum extended (default: diagnostic)",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Enable seeded probabilistic fault injection on extended suite (diverging pass@1 vs pass^k)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42)"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run end-to-end HTTP /chat/sync ablation against real configured LLM",
    )
    parser.add_argument("--trials", type=int, default=3, help="Trials per scenario (default: 3)")
    parser.add_argument("-k", type=int, default=3, help="k for pass^k consistency (default: 3)")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    parser.add_argument("--json-out", type=str, default="", help="Optional JSON output file path")
    args = parser.parse_args(argv)

    trials = max(1, args.trials)
    k_val = max(1, min(args.k, trials))
    if args.live:
        report = run_http_ablation_matrix(live=True, trials=trials, k=k_val)
    else:
        if args.suite == "extended" or args.stochastic:
            scenarios = (
                build_extended_scenarios(stochastic=True, seed=args.seed)
                if args.stochastic
                else EXTENDED_ABLATION_SCENARIOS
            )
            suite_label = f"extended-stochastic-s{args.seed}" if args.stochastic else "extended-24"
        else:
            scenarios = ABLATION_SCENARIOS
            suite_label = "diagnostic"
        report = asyncio.run(
            run_ablation_matrix(
                scenarios=scenarios,
                trials_per_scenario=trials,
                k=k_val,
                suite_name=suite_label,
            )
        )

    serialized = _serialize_report(report)
    if args.json:
        print(json.dumps(serialized, indent=2))
    else:
        print(format_ablation_markdown(report))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
