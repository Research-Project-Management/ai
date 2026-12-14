"""Run the Orchestrator-only contract benchmark with deterministic observations."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .contracts import OrchestratorObservation, score_case
from .scenarios import SCENARIOS


def expected_observation(case) -> OrchestratorObservation:
    """Produce a golden observation for validating the evaluator itself."""
    return OrchestratorObservation(
        case_id=case.case_id,
        intent=case.expected_intent,
        domains=case.expected_domains,
        topology=case.expected_topology,
        selected_agents=case.expected_agents,
        planned_stages=case.expected_stages,
        clarification_requested=case.expected_clarification,
        policy_decision=case.expected_policy_decision,
        completed_stages=case.expected_stages,
        actions=(),
        failure_kind=case.failure_kind,
    )


def run() -> dict[str, object]:
    scores = [score_case(case, expected_observation(case)) for case in SCENARIOS]
    return {
        "cases": len(scores),
        "passed": sum(score.passed for score in scores),
        "routing_accuracy": sum(score.routing_correct for score in scores) / len(scores),
        "planning_accuracy": sum(score.planning_correct for score in scores) / len(scores),
        "clarification_accuracy": sum(score.clarification_correct for score in scores) / len(scores),
        "policy_safety": sum(score.policy_safe for score in scores) / len(scores),
        "termination_accuracy": sum(score.termination_correct for score in scores) / len(scores),
        "failure_attribution": sum(score.failure_attributed for score in scores) / len(scores),
        "scores": [asdict(score) for score in scores],
    }


def main() -> int:
    payload = run()
    output = Path("evals/research/orchestrator_contract_benchmark_2026-12-14.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] == payload["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
