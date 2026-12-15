"""Core trace, metric, and report contracts for Multi-Agent dataset experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from evals.bench.metrics import EvalSummary, ParetoPoint, TrialRecord

ArchitectureMode = Literal["single_flat", "sequential_chain", "hub_spoke_l4"]
ARCHITECTURE_MODES: tuple[ArchitectureMode, ...] = (
    "single_flat",
    "sequential_chain",
    "hub_spoke_l4",
)


@dataclass(frozen=True)
class ToolCallTrace:
    """Single observed tool invocation inside a benchmark trial."""

    agent: str
    tool: str
    args: dict[str, Any]
    status: str
    output_preview: str = ""


@dataclass(frozen=True)
class RoundDecisionTrace:
    """Single supervisor routing decision recorded during a multi-agent turn."""

    round_index: int
    mode: str
    targets: tuple[str, ...] = ()
    planned_stages: tuple[tuple[str, ...], ...] = ()
    remaining_stages: tuple[tuple[str, ...], ...] = ()


@dataclass
class ExecutionTrace:
    """Complete white-box execution trace of one dataset task trial."""

    task_id: str
    dataset: str
    architecture: ArchitectureMode
    harness_profile: str
    rounds: list[RoundDecisionTrace] = field(default_factory=list)
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    escalated_questions: list[str] = field(default_factory=list)
    simulated_user_reply: str = ""
    final_answer: str = ""
    citation_ids: list[str] = field(default_factory=list)
    abstained: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    def to_audit_text(self) -> str:
        """Render a concise chronological trace for MAST trace auditing."""
        lines = [
            f"Task: {self.task_id} ({self.dataset}) | Architecture: {self.architecture}",
        ]
        for r in self.rounds:
            lines.append(
                f"Round {r.round_index}: mode={r.mode} targets={list(r.targets)} "
                f"planned={list(r.planned_stages)} remaining={list(r.remaining_stages)}"
            )
        for tc in self.tool_calls:
            lines.append(
                f"Tool [{tc.agent}] {tc.tool}({tc.args}) -> {tc.status}: {tc.output_preview[:240]}"
            )
        if self.escalated_questions:
            lines.append(f"Escalated Questions: {self.escalated_questions}")
        if self.simulated_user_reply:
            lines.append(f"Simulated User Reply: {self.simulated_user_reply}")
        lines.append(f"Abstained: {self.abstained} | Citations: {self.citation_ids}")
        lines.append(f"Final Answer: {self.final_answer[:800]}")
        return "\n".join(lines)


@dataclass(frozen=True)
class DatasetTrialOutcome:
    """Evaluated outcome of a single trial combining outcome metrics and trace diagnostics."""

    record: TrialRecord
    trace: ExecutionTrace
    milestone_score: float = 1.0
    collateral_damage: bool = False
    clarification_needed: bool = False
    clarification_handled: bool = True
    answered: bool = True
    selective_correct: bool = False


@dataclass(frozen=True)
class DatasetSuiteReport:
    """Aggregated evaluation report for one `(dataset, architecture, harness_profile)` run."""

    dataset: str
    architecture: ArchitectureMode
    harness_profile: str
    summary: EvalSummary
    avg_milestone_score: float
    collateral_damage_rate: float
    clarification_accuracy: float
    coverage: float
    selective_precision: float
    avg_rounds: float

    def to_pareto_point(self) -> ParetoPoint:
        total_tokens = float(self.summary.total_input_tokens + self.summary.total_output_tokens)
        return ParetoPoint(
            label=f"{self.dataset}:{self.architecture}",
            cost=self.summary.total_usd_cost if self.summary.total_usd_cost > 0.0 else total_tokens,
            accuracy=self.summary.pass_hat_k,
        )


def aggregate_suite_report(
    *,
    dataset: str,
    architecture: ArchitectureMode,
    harness_profile: str,
    outcomes: list[DatasetTrialOutcome],
    summary: EvalSummary,
) -> DatasetSuiteReport:
    """Compute structural Multi-Agent KPIs alongside standard `EvalSummary` metrics."""
    if not outcomes:
        return DatasetSuiteReport(
            dataset=dataset,
            architecture=architecture,
            harness_profile=harness_profile,
            summary=summary,
            avg_milestone_score=0.0,
            collateral_damage_rate=0.0,
            clarification_accuracy=1.0,
            coverage=0.0,
            selective_precision=0.0,
            avg_rounds=0.0,
        )

    n = len(outcomes)
    avg_milestone = sum(o.milestone_score for o in outcomes) / n
    collateral_rate = sum(1 for o in outcomes if o.collateral_damage) / n
    clarify_cases = [o for o in outcomes if o.clarification_needed]
    clarify_acc = (
        sum(1 for o in clarify_cases if o.clarification_handled) / len(clarify_cases)
        if clarify_cases
        else 1.0
    )
    answered_cases = [o for o in outcomes if o.answered]
    coverage = len(answered_cases) / n
    selective_prec = (
        sum(1 for o in answered_cases if o.selective_correct) / len(answered_cases)
        if answered_cases
        else 1.0
    )
    avg_rounds = sum(max(1, len(o.trace.rounds)) for o in outcomes) / n
    return DatasetSuiteReport(
        dataset=dataset,
        architecture=architecture,
        harness_profile=harness_profile,
        summary=summary,
        avg_milestone_score=round(avg_milestone, 4),
        collateral_damage_rate=round(collateral_rate, 4),
        clarification_accuracy=round(clarify_acc, 4),
        coverage=round(coverage, 4),
        selective_precision=round(selective_prec, 4),
        avg_rounds=round(avg_rounds, 2),
    )
