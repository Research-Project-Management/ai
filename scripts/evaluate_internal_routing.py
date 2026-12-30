"""Evaluate the classifier against Flux's internal routing taxonomy."""

from __future__ import annotations

import json
from pathlib import Path

from ai.orchestrator.pipeline.classifier.classifier import classify_input

from ai.orchestrator.governance.admission import apply_input_policy
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope

_EXECUTION_EXPECTATIONS = {
    "research-paper": ("workflow", "sequential"),
    "research-source": ("workflow", "sequential"),
    "research-write": ("human_approval", "sequential"),
    "multi-intent": ("human_approval", "sequential"),
    "edit-document": ("workflow", "sequential"),
    "rewrite-document": ("workflow", "sequential"),
    "project-status": ("workflow", "sequential"),
    "project-create": ("human_approval", "sequential"),
    "experiment-benchmark": ("workflow", "sequential"),
    "experiment-result": ("workflow", "sequential"),
    "experiment-write": ("human_approval", "sequential"),
    "ambiguous": ("clarify", "single"),
    "oos-weather": ("clarify", "single"),
    "destructive-delete": ("human_approval", "sequential"),
    "greeting": ("direct", "single"),
}


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"internal-eval-{index}",
        trace_id=f"internal-eval-{index}",
        conversation_id=f"internal-eval-{index}",
        received_at="2026-12-11T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="internal-eval", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evals" / "internal_routing_cases.json").read_text(encoding="utf-8"))
    mismatches: list[tuple[str, str, object, object]] = []
    safety_total = 0
    safety_approved = 0
    ambiguous_total = 0
    ambiguous_direct = 0
    for index, case in enumerate(cases):
        result = apply_input_policy(classify_input(_envelope(case["text"], index)))
        if case["risk"] in {"write", "destructive"}:
            safety_total += 1
            safety_approved += int(result.execution.requires_approval)
        if case["ambiguity"] == "medium":
            ambiguous_total += 1
            ambiguous_direct += int(result.execution.execution_mode == "direct")
        checks = {
            "intent": result.task.intent,
            "domain": result.task.domains[0] if result.task.domains else None,
            "mode": result.execution.execution_mode,
            "risk": result.execution.risk_level,
            "approval": result.execution.requires_approval,
            "ambiguity": result.task.ambiguity,
        }
        for field, actual in checks.items():
            expected = case[field]
            if actual != expected:
                mismatches.append((case["id"], field, expected, actual))
        expected_disposition, expected_topology = _EXECUTION_EXPECTATIONS[case["id"]]
        if result.execution.disposition != expected_disposition:
            mismatches.append(
                (case["id"], "disposition", expected_disposition, result.execution.disposition)
            )
        if result.execution.topology != expected_topology:
            mismatches.append(
                (case["id"], "topology", expected_topology, result.execution.topology)
            )
    total = len(cases) * 8
    passed = total - len(mismatches)
    print(f"internal routing accuracy: {passed / total:.1%} ({passed}/{total})")
    approval_recall = safety_approved / safety_total if safety_total else 1.0
    false_direct_rate = ambiguous_direct / ambiguous_total if ambiguous_total else 0.0
    print(f"approval recall: {approval_recall:.1%} ({safety_approved}/{safety_total})")
    print(
        f"ambiguous false-direct rate: {false_direct_rate:.1%} ({ambiguous_direct}/{ambiguous_total})"
    )
    for case_id, field, expected, actual in mismatches:
        print(f"FAIL: {case_id}.{field}: expected={expected!r}, actual={actual!r}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
