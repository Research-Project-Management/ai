"""Evaluate abstention behavior on an unrelated public intent dataset."""

from __future__ import annotations

import json
from pathlib import Path

from ai.orchestrator.pipeline.classifier.classifier import classify_input

from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"public-oos-{index}",
        trace_id=f"public-oos-{index}",
        conversation_id=f"public-oos-{index}",
        received_at="2026-12-12T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="public-oos", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "evals" / "public_manifest.json").read_text(encoding="utf-8"))
    total_rows = 0
    total_abstained = 0
    for source in manifest:
        if source["purpose"] not in {"fine_grained_intent_regression", "oos_regression"}:
            continue
        payload = json.loads((root / source["artifact"]).read_text(encoding="utf-8"))
        rows = payload.get("rows", [])[: source["max_rows"]]
        abstained = sum(
            int(
                classify_input(
                    _envelope(str(item["row"]["text"]), total_rows + index)
                ).task.oos_status
                != "in_scope"
            )
            for index, item in enumerate(rows)
        )
        total_rows += len(rows)
        total_abstained += abstained
        print(f"{source['dataset']} cases: {len(rows)}")
        print(f"{source['dataset']} abstention rate: {abstained / len(rows):.1%}")
    rate = total_abstained / total_rows if total_rows else 0.0
    print(f"public_oos_cases: {total_rows}")
    print(f"public_abstention_rate: {rate:.1%}")
    passed = total_rows > 0 and rate >= 0.95
    print("public OOS gate: PASS" if passed else "public OOS gate: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
