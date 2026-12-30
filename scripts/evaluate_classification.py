"""Run the small offline baseline benchmark for input classification."""

from __future__ import annotations

import json
from pathlib import Path

from ai.orchestrator.pipeline.classifier.classifier import classify_input

from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"eval-{index}",
        trace_id=f"eval-{index}",
        conversation_id=f"eval-{index}",
        received_at="2026-12-11T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="eval", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def main() -> int:
    cases_path = Path(__file__).resolve().parents[1] / "evals" / "classification_baseline.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    failures = []
    for index, case in enumerate(cases):
        actual = classify_input(_envelope(case["text"], index)).task.intent
        if actual != case["intent"]:
            failures.append((case["text"], case["intent"], actual))
    accuracy = (len(cases) - len(failures)) / len(cases)
    print(f"classification accuracy: {accuracy:.1%} ({len(cases) - len(failures)}/{len(cases)})")
    for text, expected, actual in failures:
        print(f"FAIL: {text!r}: expected={expected}, actual={actual}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
