"""Multi-Agent Dataset Experiment Runner (`single_flat` vs `sequential_chain` vs `hub_spoke_l4`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import openai
from evals.bench.metrics import (
    ErrorCategory,
    FailureClass,
    TrialRecord,
    convex_pareto_frontier,
    summarize_eval_run,
)
from evals.datasets.community_live import (
    load_bfcl_miss_param_tasks,
    load_faitheval_tasks,
    load_frames_tasks,
    run_bfcl_miss_param_trial,
    run_community_qa_trial,
)
from evals.datasets.core import (
    ARCHITECTURE_MODES,
    ArchitectureMode,
    DatasetSuiteReport,
    DatasetTrialOutcome,
    ExecutionTrace,
    aggregate_suite_report,
)
from evals.datasets.scientific_qa import load_scientific_qa_tasks, run_scientific_qa_trial
from evals.datasets.stateful_api import load_stateful_api_tasks, run_stateful_api_trial

from ai.composition.builder import build_models
from ai.shared.config.settings import Settings
from ai.shared.contracts.control_plane import (
    ContextCompactionMode,
    ContextPlanningMode,
    ContextSelectionMode,
    CoordinatorMode,
    FanoutMode,
    ReplanMode,
)
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.llm.factory import ChatRunnable

DATASET_CHOICES = (
    "stateful_api",
    "scientific_qa",
    "faitheval",
    "frames",
    "bfcl_miss_param",
    "live_stress",
    "all",
)


def _resolve_datasets(dataset: str) -> tuple[str, ...]:
    if dataset == "all":
        return ("stateful_api", "scientific_qa")
    if dataset == "live_stress":
        return ("faitheval", "frames", "bfcl_miss_param", "stateful_api")
    return (dataset,)


def _classify_eval_exception(exc: BaseException) -> ErrorCategory:
    if isinstance(exc, (openai.OpenAIError, httpx.HTTPError, OSError)):
        return "provider_failure"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "runtime_failure"


def _classify_failure_class(error_category: ErrorCategory) -> FailureClass:
    if error_category in {"provider_failure", "timeout"}:
        return "transient_infrastructure"
    if error_category == "runtime_failure":
        return "permanent_execution"
    return "none"


async def run_dataset_experiment(
    *,
    dataset: str = "all",
    architectures: tuple[ArchitectureMode, ...] = ARCHITECTURE_MODES,
    harness_profile: str = "bare",
    live: bool = False,
    trials: int = 3,
    k: int = 3,
    seed: int = 42,
    limit: int | None = None,
    data_path: Path | None = None,
    cache_dir: Path | None = None,
    hf_dataset: str = "",
    hf_config: str = "LitQA2",
    hf_split: str = "train",
    mast_audit: bool = False,
    failed_traces_out: list[dict[str, Any]] | None = None,
    progress: bool = False,
    on_suite_complete: Any = None,
    context_planning_mode: ContextPlanningMode = "adaptive",
    context_compaction_mode: ContextCompactionMode = "enabled",
    context_selection_mode: ContextSelectionMode = "scoped",
    coordinator_mode: CoordinatorMode = "validated",
    fanout_mode: FanoutMode = "planned",
    replan_mode: ReplanMode = "enabled",
) -> list[DatasetSuiteReport]:
    """Run controlled Multi-Agent experiments across selected datasets and architectures."""
    live_root_llm: ChatRunnable | None = None
    live_agent_llm: ChatRunnable | None = None
    live_orchestrator_llm: ChatRunnable | None = None
    judge_llm: Any = None
    if live:
        settings = Settings()
        # Deterministic sampling makes architecture comparisons reproducible; this
        # is evaluation-only and does not change production model temperature.
        models = build_models(settings, temperature=0.0)
        if mast_audit:
            judge_llm = live_root_llm
        live_root_llm = models.default
        live_agent_llm = models.execution
        live_orchestrator_llm = models.orchestrator

    selected_datasets = _resolve_datasets(dataset)
    reports: list[DatasetSuiteReport] = []

    for ds_name in selected_datasets:
        if ds_name == "stateful_api":
            tasks = load_stateful_api_tasks(data_path=data_path, limit=limit)
        elif ds_name == "scientific_qa":
            tasks = load_scientific_qa_tasks(
                data_path=data_path,
                hf_dataset=hf_dataset,
                hf_config=hf_config,
                hf_split=hf_split,
                limit=limit,
            )
        elif ds_name == "faitheval":
            tasks = load_faitheval_tasks(limit=limit or 10, cache_dir=cache_dir)
        elif ds_name == "frames":
            tasks = load_frames_tasks(limit=limit or 6, cache_dir=cache_dir)
        elif ds_name == "bfcl_miss_param":
            tasks = load_bfcl_miss_param_tasks(limit=limit or 6, cache_dir=cache_dir)
        else:
            raise ValueError(f"Unsupported dataset: {ds_name}")

        for arch in architectures:
            outcomes: list[DatasetTrialOutcome] = []
            for task_idx, task in enumerate(tasks):
                for trial_idx in range(max(1, trials)):
                    trial_seed = seed + task_idx * 97 + trial_idx * 13
                    t0 = time.perf_counter()
                    try:
                        if ds_name == "stateful_api":
                            outcome = await run_stateful_api_trial(
                                task,
                                architecture=arch,
                                harness_profile=harness_profile,
                                live_llm=live_agent_llm,
                                live_root_llm=live_root_llm,
                                live_orchestrator_llm=live_orchestrator_llm,
                                judge_llm=judge_llm,
                                mast_audit=mast_audit,
                                seed=trial_seed,
                                context_planning_mode=context_planning_mode,
                                context_compaction_mode=context_compaction_mode,
                                context_selection_mode=context_selection_mode,
                                coordinator_mode=coordinator_mode,
                                fanout_mode=fanout_mode,
                                replan_mode=replan_mode,
                            )
                        elif ds_name == "scientific_qa":
                            outcome = await run_scientific_qa_trial(
                                task,
                                architecture=arch,
                                harness_profile=harness_profile,
                                live_llm=live_agent_llm,
                                live_root_llm=live_root_llm,
                                live_orchestrator_llm=live_orchestrator_llm,
                                judge_llm=judge_llm,
                                mast_audit=mast_audit,
                                seed=trial_seed,
                                context_planning_mode=context_planning_mode,
                                context_compaction_mode=context_compaction_mode,
                                context_selection_mode=context_selection_mode,
                                coordinator_mode=coordinator_mode,
                                fanout_mode=fanout_mode,
                                replan_mode=replan_mode,
                            )
                        elif ds_name in {"faitheval", "frames"}:
                            if (
                                live_agent_llm is None
                                or live_orchestrator_llm is None
                                or live_root_llm is None
                            ):
                                raise RuntimeError(f"Dataset '{ds_name}' requires --live mode.")
                            outcome = await run_community_qa_trial(
                                task,
                                dataset_label=ds_name,
                                architecture=arch,
                                harness_profile=harness_profile,
                                root_llm=live_root_llm,
                                agent_llm=live_agent_llm,
                                judge_llm=judge_llm,
                                orchestrator_llm=live_orchestrator_llm,
                                mast_audit=mast_audit,
                                seed=trial_seed,
                            )
                        else:
                            if (
                                live_agent_llm is None
                                or live_orchestrator_llm is None
                                or live_root_llm is None
                            ):
                                raise RuntimeError(
                                    "Dataset 'bfcl_miss_param' requires --live mode."
                                )
                            outcome = await run_bfcl_miss_param_trial(
                                task,
                                architecture=arch,
                                harness_profile=harness_profile,
                                root_llm=live_root_llm,
                                agent_llm=live_agent_llm,
                                judge_llm=judge_llm,
                                orchestrator_llm=live_orchestrator_llm,
                                mast_audit=mast_audit,
                            )
                    except (
                        openai.OpenAIError,
                        httpx.HTTPError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        OSError,
                        TimeoutError,
                    ) as exc:
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        cid = str(task.get("task_id") or f"{ds_name}_{task_idx}")
                        crash_trace = ExecutionTrace(
                            task_id=cid,
                            dataset=ds_name,
                            architecture=arch,
                            harness_profile=harness_profile,
                            final_answer=f"[UNHANDLED_GRAPH_EXCEPTION] {type(exc).__name__}: {exc}",
                            latency_ms=elapsed_ms,
                        )
                        error_category = _classify_eval_exception(exc)
                        outcome = DatasetTrialOutcome(
                            record=TrialRecord(
                                case_id=cid,
                                suite=ds_name,
                                passed=False,
                                latency_ms=elapsed_ms,
                                mast_codes=(),
                                error=f"{type(exc).__name__}: {exc}",
                                error_category=error_category,
                                failure_class=_classify_failure_class(error_category),
                            ),
                            trace=crash_trace,
                            milestone_score=0.0,
                            collateral_damage=False,
                            clarification_needed=(ds_name == "bfcl_miss_param"),
                            clarification_handled=False,
                            answered=False,
                            selective_correct=False,
                        )
                    outcomes.append(outcome)
                    if progress:
                        rec = outcome.record
                        status_lbl = "PASS" if rec.passed else "FAIL"
                        mast_lbl = ",".join(rec.mast_codes) if rec.mast_codes else "-"
                        print(
                            f"[{ds_name} | {arch} | task {task_idx + 1}/{len(tasks)} "
                            f"trial {trial_idx + 1}/{max(1, trials)}] {rec.case_id} -> {status_lbl} "
                            f"(ms={outcome.milestone_score:.2f}, lat={rec.latency_ms:.0f}ms, "
                            f"tok={rec.input_tokens + rec.output_tokens}, mast={mast_lbl})",
                            flush=True,
                        )
                    if failed_traces_out is not None and not outcome.record.passed:
                        failed_traces_out.append(
                            {
                                "dataset": ds_name,
                                "architecture": arch,
                                "task_id": outcome.record.case_id,
                                "mast_codes": list(outcome.record.mast_codes),
                                "error_category": outcome.record.error_category,
                                "failure_class": outcome.record.failure_class,
                                "error": outcome.record.error,
                                "milestone_score": outcome.milestone_score,
                                "collateral_damage": outcome.collateral_damage,
                                "expected": task.get("expected_answers")
                                or task.get("expected_followup_calls")
                                or task.get("milestones"),
                                "prompt": task.get("question")
                                or task.get("ambiguous_prompt")
                                or task.get("prompt"),
                                "audit_trace": outcome.trace.to_audit_text(),
                            }
                        )

            summary = summarize_eval_run([o.record for o in outcomes], k=k)
            reports.append(
                aggregate_suite_report(
                    dataset=ds_name,
                    architecture=arch,
                    harness_profile=harness_profile,
                    outcomes=outcomes,
                    summary=summary,
                )
            )
            if callable(on_suite_complete):
                on_suite_complete(reports)
    return reports


def format_experiment_markdown(reports: list[DatasetSuiteReport], *, mode_label: str) -> str:
    """Format comparative Multi-Agent experiment tables, Pareto frontier, and MAST diagnostics."""
    lines = [
        f"# Multi-Agent Architecture Experiment Report (`{mode_label}`)",
        "",
        "| Dataset | Architecture | Profile | Cases | pass@1 | pass@1 CI95 | pass^k | pass^k CI95 | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | USD/success | MAST Failures |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for rep in reports:
        s = rep.summary
        total_tok = s.total_input_tokens + s.total_output_tokens
        mast_str = (
            ", ".join(f"{code}:{cnt}" for code, cnt in s.mast_counts.items())
            if s.mast_counts
            else "0"
        )
        lines.append(
            f"| `{rep.dataset}` | `{rep.architecture}` | `{rep.harness_profile}` | "
            f"{s.total_cases} | {s.pass_at_1:.2f} | {s.pass_at_1_ci95} | "
            f"{s.pass_hat_k:.2f} | {s.pass_hat_k_ci95} | "
            f"{rep.avg_milestone_score:.2f} | {rep.collateral_damage_rate:.2f} | "
            f"{rep.clarification_accuracy:.2f} | {rep.coverage:.2f} | "
            f"{rep.selective_precision:.2f} | {s.p50_latency_ms:.0f} | "
            f"{s.p95_latency_ms:.0f} | {s.max_latency_ms:.0f} | {total_tok} | "
            f"{s.cost_per_successful_task if s.cost_per_successful_task is not None else 'n/a'} | {mast_str} |"
        )

    by_ds: dict[str, list[DatasetSuiteReport]] = {}
    for rep in reports:
        by_ds.setdefault(rep.dataset, []).append(rep)

    lines.append("")
    lines.append("## Cost-Accuracy Pareto Frontier")
    for ds_name, ds_reports in by_ds.items():
        frontier = convex_pareto_frontier([r.to_pareto_point() for r in ds_reports])
        labels = ", ".join(
            f"`{pt.label}` (acc={pt.accuracy:.2f}, tok={int(pt.cost)})" for pt in frontier
        )
        lines.append(f"- **`{ds_name}`**: {labels}")
    return "\n".join(lines)


def serialize_reports_json(reports: list[DatasetSuiteReport]) -> str:
    """Serialize experiment reports to structured JSON for longitudinal tracking."""
    payload = [
        {
            "dataset": r.dataset,
            "architecture": r.architecture,
            "harness_profile": r.harness_profile,
            "total_cases": r.summary.total_cases,
            "trials_per_case": r.summary.trials_per_case,
            "k": r.summary.k,
            "pass_at_1": r.summary.pass_at_1,
            "pass_at_1_ci95": r.summary.pass_at_1_ci95,
            "pass_hat_k": r.summary.pass_hat_k,
            "pass_hat_k_ci95": r.summary.pass_hat_k_ci95,
            "error_category_counts": r.summary.error_category_counts,
            "failure_class_counts": r.summary.failure_class_counts,
            "avg_milestone_score": r.avg_milestone_score,
            "collateral_damage_rate": r.collateral_damage_rate,
            "clarification_accuracy": r.clarification_accuracy,
            "coverage": r.coverage,
            "selective_precision": r.selective_precision,
            "avg_rounds": r.avg_rounds,
            "avg_latency_ms": r.summary.avg_latency_ms,
            "p50_latency_ms": r.summary.p50_latency_ms,
            "p95_latency_ms": r.summary.p95_latency_ms,
            "max_latency_ms": r.summary.max_latency_ms,
            "total_input_tokens": r.summary.total_input_tokens,
            "total_output_tokens": r.summary.total_output_tokens,
            "total_usd_cost": r.summary.total_usd_cost,
            "successful_trials": r.summary.successful_trials,
            "cost_per_successful_task": r.summary.cost_per_successful_task,
            "mast_counts": r.summary.mast_counts,
        }
        for r in reports
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> int:
    preset_choices = sorted(HarnessProfile.named_presets().keys())
    parser = argparse.ArgumentParser(
        description="Run Multi-Agent L4 dataset experiments (default: Harness disabled / bare)."
    )
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default="all",
        help="Benchmark suite to run (default: all)",
    )
    parser.add_argument(
        "--architecture",
        choices=(*ARCHITECTURE_MODES, "compare"),
        default="compare",
        help="Single architecture or head-to-head comparison across all 3 topologies",
    )
    parser.add_argument(
        "--harness-profile",
        choices=preset_choices,
        default="bare",
        help="HarnessProfile preset (defaults to 'bare' to test pure Multi-Agent L4)",
    )
    parser.add_argument("--live", action="store_true", help="Use live configured LLM from .env")
    parser.add_argument("--offline", action="store_true", help="Run seeded offline evaluation")
    parser.add_argument("--trials", type=int, default=3, help="Trials per task (default: 3)")
    parser.add_argument("-k", type=int, default=3, help="k for pass^k (default: 3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--limit", type=int, default=None, help="Max tasks per dataset")
    parser.add_argument(
        "--data-path", type=Path, default=None, help="Custom JSON/JSONL dataset file"
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Local cache dir for HF rows")
    parser.add_argument("--traces-out", type=Path, default=None, help="Dump failed traces to JSON")
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default="",
        help="Optional Hugging Face dataset repo (e.g. futurehouse/lab-bench)",
    )
    parser.add_argument("--hf-config", type=str, default="LitQA2", help="HF config subset")
    parser.add_argument("--hf-split", type=str, default="train", help="HF split name")
    parser.add_argument(
        "--mast-audit", action="store_true", help="Run LLM MAST judge on live failures"
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional output path (.md or .json) to save the experiment report",
    )
    args = parser.parse_args(argv)

    use_live = bool(args.live and not args.offline)
    archs: tuple[ArchitectureMode, ...] = (
        ARCHITECTURE_MODES if args.architecture == "compare" else (args.architecture,)
    )
    failed_traces: list[dict[str, Any]] = []
    mode_label = f"{'live' if use_live else 'offline'}-s{args.seed}-profile={args.harness_profile}"

    def _flush_outputs(partial_reports: list[DatasetSuiteReport]) -> None:
        if args.traces_out is not None:
            args.traces_out.parent.mkdir(parents=True, exist_ok=True)
            args.traces_out.write_text(
                json.dumps(failed_traces, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if args.report_out is not None and partial_reports:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            if args.report_out.suffix.lower() == ".json":
                args.report_out.write_text(
                    serialize_reports_json(partial_reports), encoding="utf-8"
                )
            else:
                args.report_out.write_text(
                    format_experiment_markdown(partial_reports, mode_label=mode_label),
                    encoding="utf-8",
                )

    reports = asyncio.run(
        run_dataset_experiment(
            dataset=args.dataset,
            architectures=archs,
            harness_profile=args.harness_profile,
            live=use_live,
            trials=args.trials,
            k=args.k,
            seed=args.seed,
            limit=args.limit,
            data_path=args.data_path,
            cache_dir=args.cache_dir,
            hf_dataset=args.hf_dataset,
            hf_config=args.hf_config,
            hf_split=args.hf_split,
            mast_audit=args.mast_audit,
            failed_traces_out=failed_traces,
            progress=use_live,
            on_suite_complete=_flush_outputs,
        )
    )
    md_report = format_experiment_markdown(reports, mode_label=mode_label)
    print(md_report)
    _flush_outputs(reports)

    l4_reports = [r for r in reports if r.architecture == "hub_spoke_l4"]
    if not use_live and l4_reports and any(r.summary.pass_hat_k < 1.0 for r in l4_reports):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
