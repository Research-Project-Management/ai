"""Evaluate the production support-judge prompt on labelled claim/evidence cases."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import Any

from evals.rag.official_benchmarks import DEFAULT_QASPER, _qasper_paragraphs
from langchain_core.messages import HumanMessage

from ai.agents.rag.workflow.prompts import build_support_prompt
from ai.shared.config.settings import load_settings
from ai.shared.llm.factory import build_chat_model
from ai.shared.llm.output import extract_text, parse_json_object


def _load_cases(path: Path, max_cases: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases", [])
    by_label: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        by_label.setdefault(str(case.get("label", "insufficient")), []).append(case)
    labels = sorted(by_label)
    selected: list[dict[str, Any]] = []
    cursor = 0
    while len(selected) < max_cases and labels:
        label = labels[cursor % len(labels)]
        if by_label[label]:
            selected.append(by_label[label].pop(0))
        labels = [item for item in labels if by_label[item]]
        cursor += 1
    return selected


def _evidence_map(path: Path) -> dict[str, list[str]]:
    corpus = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, list[str]] = {}
    for paper in corpus.values():
        texts = _qasper_paragraphs(paper)
        for question in paper.get("qas", []):
            result[str(question.get("question_id"))] = texts
    return result


async def _judge(
    llm: Any,
    case: dict[str, Any],
    texts: dict[str, list[str]],
    semaphore: asyncio.Semaphore,
    *,
    attempts: int,
    request_timeout: float,
    retry_backoff: float,
) -> dict[str, Any]:
    paragraphs = texts.get(str(case["question_id"]), [])
    evidence = [paragraphs[index] for index in case.get("evidence_ids", []) if isinstance(index, int) and 0 <= index < len(paragraphs)]
    evidence_text = "\n\n".join(f"evidence-{i}: {text}" for i, text in enumerate(evidence, start=1)) or "<NO EVIDENCE>"
    prompt = (
        f"Claim:\n{case['claim']}\n\nEvidence:\n{evidence_text}\n\n"
        "Return JSON only with exactly one claims item. Use status supported, partial, "
        "contradicted, or insufficient."
    )
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        try:
            async with semaphore:
                response = await asyncio.wait_for(
                    llm.ainvoke([HumanMessage(content=f"{build_support_prompt()}\n\n{prompt}")]),
                    timeout=request_timeout,
                )
            payload = parse_json_object(extract_text(response.content))
            item = payload.get("claims", [])[0] if payload and isinstance(payload.get("claims"), list) else {}
            predicted = str(item.get("status", "invalid"))
            if predicted not in {"supported", "partial", "contradicted", "insufficient"}:
                raise ValueError("judge returned an invalid support status")
            return {
                "case_id": case["case_id"],
                "gold": case["label"],
                "predicted": predicted,
                "attempts": attempt,
            }
        except Exception as exc:  # noqa: BLE001 - evaluator records provider failures as data.
            errors.append(type(exc).__name__)
            if attempt < attempts:
                await asyncio.sleep(retry_backoff * (2 ** (attempt - 1)) + random.uniform(0, 0.25))
    return {
        "case_id": case["case_id"],
        "gold": case["label"],
        "predicted": "error",
        "attempts": attempts,
        "errors": errors,
    }


async def run(
    cases_path: Path,
    qasper_path: Path,
    output: Path,
    max_cases: int,
    *,
    concurrency: int,
    attempts: int,
    request_timeout: float,
    retry_backoff: float,
) -> None:
    settings = load_settings()
    # The timeout must cover the complete primary -> configured fallback chain.
    # Each individual provider is capped at 30s; the evaluator gives the chain 75s.
    llm = build_chat_model(settings.llm, role="specialist", temperature=0.0, timeout=30.0)
    cases = _load_cases(cases_path, max_cases)
    texts = _evidence_map(qasper_path)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results = await asyncio.gather(
        *[
            _judge(
                llm,
                case,
                texts,
                semaphore,
                attempts=max(1, attempts),
                request_timeout=request_timeout,
                retry_backoff=retry_backoff,
            )
            for case in cases
        ]
    )
    valid = [row for row in results if row["predicted"] != "error"]
    labels = sorted({row["gold"] for row in valid} | {row["predicted"] for row in valid})
    confusion = {gold: {pred: 0 for pred in labels} for gold in labels}
    for row in valid:
        confusion[row["gold"]][row["predicted"]] += 1
    per_class: dict[str, float] = {}
    for label in labels:
        tp = confusion[label].get(label, 0)
        fp = sum(confusion[other].get(label, 0) for other in labels if other != label)
        fn = sum(value for pred, value in confusion[label].items() if pred != label)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        per_class[label] = round(2 * precision * recall / max(1e-12, precision + recall), 6)
    report = {
        "cases_requested": len(cases),
        "cases_completed": len(valid),
        "provider_errors": len(results) - len(valid),
        "completion_rate": round(len(valid) / max(1, len(results)), 6),
        "evaluation_config": {
            "concurrency": concurrency,
            "attempts": attempts,
            "request_timeout_seconds": request_timeout,
            "retry_backoff_seconds": retry_backoff,
            "provider_chain_timeout_note": "30s per provider; 75s chain budget",
        },
        "macro_f1": round(sum(per_class.values()) / max(1, len(per_class)), 6),
        "per_class_f1": per_class,
        "confusion": confusion,
        "results": results,
        "note": "LLM judge is evaluated against QASPER-derived labels; it is not used to create those labels.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"results", "confusion"}}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate semantic claim/evidence support judge")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=75.0)
    parser.add_argument("--retry-backoff", type=float, default=1.0)
    args = parser.parse_args()
    asyncio.run(
        run(
            args.cases,
            args.qasper,
            args.output,
            max(1, args.max_cases),
            concurrency=args.concurrency,
            attempts=args.attempts,
            request_timeout=args.request_timeout,
            retry_backoff=args.retry_backoff,
        )
    )


if __name__ == "__main__":
    main()
