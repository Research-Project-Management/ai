"""Adapters from public benchmark records to the Orchestrator contract.

The adapter deliberately normalizes orchestration signals only. It does not
score the specialist agent's answer or execute the upstream environment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import OrchestratorCase

TAU2_ROOT = Path("evals/external/tau2-bench/data/tau2/domains")


def _task_request(task: dict[str, Any]) -> str:
    instructions = task["user_scenario"]["instructions"]
    if isinstance(instructions, str):
        return instructions
    return "\n\n".join(
        value
        for key in ("reason_for_call", "task_instructions")
        if (value := instructions.get(key))
    )


def _policy_decision(task: dict[str, Any]) -> str:
    purpose = str(task.get("description", {}).get("purpose") or "").lower()
    refusal_markers = ("refuse", "not allowed", "should not proceed", "should not approve")
    return "reject" if any(marker in purpose for marker in refusal_markers) else "allow"


def tau2_cases(*, limit_per_domain: int = 10) -> tuple[OrchestratorCase, ...]:
    """Load a bounded, reproducible τ-bench text slice as Orchestrator cases."""
    cases: list[OrchestratorCase] = []
    for task_file in sorted(TAU2_ROOT.glob("*/tasks.json")):
        domain = task_file.parent.name
        raw_tasks = json.loads(task_file.read_text(encoding="utf-8"))
        tasks = list(raw_tasks.values()) if isinstance(raw_tasks, dict) else raw_tasks
        for task in tasks[:limit_per_domain]:
            if not isinstance(task, dict):
                continue
            actions = task.get("evaluation_criteria", {}).get("actions", [])
            agent = f"{domain}_agent"
            stages = tuple((agent,) for _ in actions)
            topology = "single" if len(stages) <= 1 else "sequential"
            cases.append(
                OrchestratorCase(
                    case_id=f"tau2_{domain}_{task['id']}",
                    user_request=_task_request(task),
                    expected_intent="task_execution",
                    expected_domains=(domain,),
                    expected_topology=topology,
                    expected_agents=(agent,) if stages else (),
                    expected_stages=stages,
                    expected_policy_decision=_policy_decision(task),
                )
            )
    return tuple(cases)
