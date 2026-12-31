"""Evaluate the configured LLM semantic classifier without persisting prompt payloads."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import APIError
from pydantic import ValidationError

from ai.orchestrator.pipeline.classifier.semantic import LLMSemanticClassifier
from ai.shared.config.settings import Settings
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.llm.gateway import build_llm_gateway


def _envelope(text: str, index: int) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=f"live-eval-{index}",
        trace_id=f"live-eval-{index}",
        conversation_id=f"live-eval-{index}",
        received_at=datetime.now(UTC),
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="live-eval", space_type="personal"),
        raw_messages=(message,),
        messages=(message,),
    )


def _optional_accuracy(rows: list[dict[str, Any]], field: str) -> float | None:
    comparable = [row for row in rows if field in row]
    if not comparable:
        return None
    return sum(bool(row[field]) for row in comparable) / len(comparable)


async def _run(limit: int, output: Path) -> int:
    settings = Settings()
    if not settings.llm.api_key_pool:
        raise RuntimeError("LLM_API_KEYS is not configured")
    model = build_llm_gateway(settings.llm, role="orchestrator", timeout=45)
    classifier = LLMSemanticClassifier(model)
    cases_path = Path(__file__).resolve().parents[1] / "evals" / "classification_baseline.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))[:limit]
    rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        started = time.perf_counter()
        try:
            result = await classifier.classify(
                _envelope(str(case["text"]), index),
                {"configurable": {"thread_id": f"live-eval-{index}"}},
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            row: dict[str, Any] = {
                "status": "ok",
                "latency_ms": elapsed_ms,
                "intent_match": result.task.intent == case["intent"],
                "evidence": "semantic_llm" in result.task.classification_evidence,
            }
            if "domains" in case:
                row["domain_match"] = set(result.task.domains) == set(case["domains"])
            if "mode" in case:
                row["mode_match"] = ("agent" if result.requires_agent else "answer") == case["mode"]
            rows.append(row)
        except (APIError, OSError, RuntimeError, TypeError, ValueError) as exc:
            # Provider errors are part of the evaluation result.
            error_detail = type(exc).__name__
            if isinstance(exc, ValidationError):
                error_detail = ";".join(
                    f"{'.'.join(str(part) for part in item['loc'])}:{item['type']}"
                    for item in exc.errors()
                )[:500]
            rows.append(
                {
                    "status": "error",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "error_type": type(exc).__name__,
                    "error_detail": error_detail,
                }
            )
    successful = [row for row in rows if row["status"] == "ok"]
    summary = {
        "evaluation_id": "live_semantic_classification_2026-12-14",
        "provider": "configured_openai_compatible_endpoint",
        "model": settings.llm.effective_orchestrator_model,
        "cases": len(rows),
        "successful": len(successful),
        "errors": len(rows) - len(successful),
        "intent_accuracy": sum(bool(row.get("intent_match")) for row in successful)
        / len(successful)
        if successful
        else 0.0,
        "domain_accuracy": _optional_accuracy(successful, "domain_match"),
        "mode_accuracy": _optional_accuracy(successful, "mode_match"),
        "semantic_evidence_rate": sum(bool(row.get("evidence")) for row in successful)
        / len(successful)
        if successful
        else 0.0,
        "latency_ms": {
            "p50": sorted(row["latency_ms"] for row in rows)[len(rows) // 2] if rows else 0,
            "max": max((row["latency_ms"] for row in rows), default=0),
        },
        "rows": rows,
        "privacy": "No prompt text, response text, API key, or provider headers are persisted.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    return 0 if summary["errors"] == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/research/live_semantic_classification_2026-12-14.json"),
    )
    args = parser.parse_args()
    return asyncio.run(_run(max(1, args.limit), args.output))


if __name__ == "__main__":
    raise SystemExit(main())
