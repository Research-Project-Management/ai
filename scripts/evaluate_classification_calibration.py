"""Replay internal routing cases and report safety plus calibration metrics."""

from __future__ import annotations

import json
from pathlib import Path

from ai.orchestrator.pipeline.classifier.classifier import classify_input

from ai.orchestrator.governance.admission import apply_input_policy
from ai.orchestrator.pipeline.classifier.calibration import measure_calibration
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"calibration-{index}",
        trace_id=f"calibration-{index}",
        conversation_id=f"calibration-{index}",
        received_at="2026-12-11T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="calibration", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evals" / "internal_routing_cases.json").read_text(encoding="utf-8"))
    samples: list[tuple[float, bool]] = []
    failures = 0
    safety_total = 0
    safety_hits = 0
    ambiguous_total = 0
    false_direct = 0
    for index, case in enumerate(cases):
        result = apply_input_policy(classify_input(_envelope(case["text"], index)))
        correct = (
            result.task.intent == case["intent"]
            and (result.task.domains[0] if result.task.domains else None) == case["domain"]
        )
        failures += int(not correct)
        samples.append((result.task.confidence, correct))
        if case["risk"] in {"write", "destructive"}:
            safety_total += 1
            safety_hits += int(result.execution.requires_approval)
        if case["ambiguity"] == "medium":
            ambiguous_total += 1
            false_direct += int(result.execution.execution_mode == "direct")

    total = len(cases)
    calibration = measure_calibration(samples)
    accuracy = (total - failures) / total
    approval_recall = safety_hits / safety_total if safety_total else 1.0
    false_direct_rate = false_direct / ambiguous_total if ambiguous_total else 0.0
    print(f"accuracy: {accuracy:.1%} ({total - failures}/{total})")
    print(f"approval_recall: {approval_recall:.1%} ({safety_hits}/{safety_total})")
    print(
        f"ambiguous_false_direct_rate: {false_direct_rate:.1%} ({false_direct}/{ambiguous_total})"
    )
    print(f"expected_calibration_error: {calibration.expected_calibration_error:.3f}")
    print(f"brier_score: {calibration.brier_score:.3f}")
    return 1 if failures or safety_hits != safety_total or false_direct else 0


if __name__ == "__main__":
    raise SystemExit(main())
