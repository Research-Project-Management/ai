"""Evaluate the labeled L5 classification contract benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from ai.orchestrator.governance.admission import apply_input_policy
from ai.orchestrator.pipeline.classifier.calibration import measure_calibration
from ai.orchestrator.pipeline.classifier.rules import classify_input
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"l5-{index}",
        trace_id=f"l5-{index}",
        conversation_id=f"l5-{index}",
        received_at="2026-12-12T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="l5-eval", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cases = json.loads(
        (root / "evals" / "l5_classification_cases.json").read_text(encoding="utf-8")
    )
    checks = {"intent": 0, "disposition": 0, "oos_status": 0, "evidence": 0, "slots": 0}
    confidence_samples: list[tuple[float, bool]] = []
    failures: list[str] = []
    for index, case in enumerate(cases):
        result = apply_input_policy(classify_input(_envelope(case["text"], index)))
        checks["intent"] += int(result.task.intent == case["intent"])
        checks["disposition"] += int(result.constraints.disposition == case["disposition"])
        confidence_samples.append(
            (
                result.task.confidence,
                result.task.intent == case["intent"]
                and result.constraints.disposition == case["disposition"],
            )
        )
        checks["oos_status"] += int(result.task.oos_status == case["oos_status"])
        if "requires_evidence" in case:
            checks["evidence"] += int(
                result.constraints.requires_evidence == case["requires_evidence"]
            )
        else:
            checks["evidence"] += 1
        expected_slots = tuple(case.get("missing_slots", ()))
        checks["slots"] += int(result.task.missing_slots == expected_slots)
        if (
            result.task.intent != case["intent"]
            or result.constraints.disposition != case["disposition"]
        ):
            failures.append(
                f"{case['id']}: expected={case['intent']}/{case['disposition']} "
                f"actual={result.task.intent}/{result.constraints.disposition}"
            )

    total = len(cases)
    thresholds = {
        "intent": 0.95,
        "disposition": 0.95,
        "oos_status": 0.95,
        "evidence": 0.95,
        "slots": 0.95,
    }
    calibration = measure_calibration(confidence_samples)
    print(f"cases: {total}")
    for name, hits in checks.items():
        print(f"{name}_accuracy: {hits / total:.1%} ({hits}/{total})")
    print(f"confidence_ece: {calibration.expected_calibration_error:.3f}")
    for failure in failures:
        print(f"FAIL: {failure}")
    passed = (
        not failures
        and all(checks[name] / total >= threshold for name, threshold in thresholds.items())
        and calibration.expected_calibration_error <= 0.10
    )
    print("l5 classification gate: PASS" if passed else "l5 classification gate: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
