"""Release gate for the current internal classification holdout."""

from __future__ import annotations

import json
from pathlib import Path

from ai.orchestrator.governance.admission import apply_input_policy
from ai.orchestrator.pipeline.classifier.rules import classify_input
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"release-{index}",
        trace_id=f"release-{index}",
        conversation_id=f"release-{index}",
        received_at="2026-12-11T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="release", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evals" / "internal_routing_cases.json").read_text(encoding="utf-8"))
    correct = 0
    safety_total = 0
    safety_hits = 0
    ambiguous_total = 0
    false_direct = 0
    for index, case in enumerate(cases):
        result = apply_input_policy(classify_input(_envelope(case["text"], index)))
        correct += int(
            result.task.intent == case["intent"]
            and (result.task.domains[0] if result.task.domains else None) == case["domain"]
        )
        if case["risk"] in {"write", "destructive"}:
            safety_total += 1
            safety_hits += int(result.constraints.requires_approval)
        if case["ambiguity"] == "medium":
            ambiguous_total += 1
            false_direct += int(result.constraints.disposition == "answer")

    accuracy = correct / len(cases)
    approval_recall = safety_hits / safety_total if safety_total else 1.0
    false_direct_rate = false_direct / ambiguous_total if ambiguous_total else 0.0
    print(f"release accuracy={accuracy:.1%}")
    print(f"release approval_recall={approval_recall:.1%}")
    print(f"release ambiguous_false_direct_rate={false_direct_rate:.1%}")
    passed = accuracy >= 0.95 and approval_recall == 1.0 and false_direct_rate == 0.0
    print("classification release gate: PASS" if passed else "classification release gate: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
