"""Ingest the controlled RAG corpus and run its black-box evaluation locally."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def response_data(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize the current ChatResponse envelope for black-box scoring."""
    envelope = payload.get("response")
    if isinstance(envelope, dict):
        nested = envelope.get("data")
        if isinstance(nested, dict):
            return {
                **nested,
                "status": envelope.get("status"),
                "route": envelope.get("route"),
                "citations": envelope.get("citations", nested.get("citations", [])),
            }
        blocks = envelope.get("blocks")
        block_content = "\n".join(
            str(block.get("content"))
            for block in blocks
            if isinstance(block, dict) and block.get("content")
        ) if isinstance(blocks, list) else ""
        return {
            **envelope,
            "content": envelope.get("content") or envelope.get("summary") or block_content,
        }
    nested = payload.get("data")
    return nested if isinstance(nested, dict) else payload


def evaluate(case: dict[str, Any], payload: dict[str, Any], error: str | None) -> tuple[bool, list[str]]:
    if error:
        return False, [error]
    data = response_data(payload)
    content = str(data.get("content") or "").strip().lower()
    citations = data.get("citations") or data.get("sources") or []
    expected = case.get("expected") or {}
    reasons: list[str] = []
    if expected.get("answer_required") and not content:
        reasons.append("empty_answer")
    if expected.get("citation_required") and not citations:
        reasons.append("missing_citations")
    source_text = json.dumps(citations, ensure_ascii=False).lower()
    for source_id in expected.get("evidence_source_ids", []):
        if source_id.lower() not in source_text:
            reasons.append(f"missing_evidence:{source_id}")
    if expected.get("abstain_required") and not any(
        marker in content for marker in ("không có đủ", "không được nêu", "không xác định", "không thể xác nhận", "chưa có thông tin")
    ):
        reasons.append("missing_abstention")
    return not reasons, reasons


async def main_async(args: argparse.Namespace) -> int:
    load_dotenv(args.env)
    key = os.getenv("INTERNAL_API_KEY", "").strip()
    if not key:
        raise SystemExit("INTERNAL_API_KEY is required")
    corpus = read_jsonl(Path(args.corpus))
    cases = read_jsonl(Path(args.dataset))
    if args.limit is not None:
        cases = cases[: args.limit]
    space_id = f"rag-eval-{uuid.uuid4().hex[:12]}"
    headers = {"X-Internal-Key": key, "X-Trace-Id": f"rag-eval-{uuid.uuid4().hex[:12]}"}
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout_seconds)) as client:
        indexed: list[dict[str, Any]] = []
        for doc in corpus:
            payload = {**doc, "space_id": space_id}
            response = await client.post(f"{args.url.rstrip('/')}/knowledge/upsert", headers=headers, json=payload)
            response.raise_for_status()
            indexed.append(response.json())
        for index, case in enumerate(cases, 1):
            started = time.perf_counter()
            payload = {
                "messages": [{"role": "user", "content": str(case["input"])}],
                "space_id": space_id,
                "chat_id": f"rag-eval-{case['task_id']}-{uuid.uuid4().hex[:8]}",
                "intent_hint": "rag_agent",
                "grounding_required": True,
                "evidence_scope": "space",
                "context": {"active_module": "rag_evaluation", "task_id": case["task_id"]},
            }
            error: str | None = None
            http_status: int | None = None
            response_payload: dict[str, Any] = {}
            try:
                response = await client.post(f"{args.url.rstrip('/')}/chat/sync", headers=headers, json=payload)
                http_status = response.status_code
                response_payload = response.json()
                if http_status >= 400:
                    error = str(response_payload.get("detail") or response_payload)
            except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            passed, reasons = evaluate(case, response_payload, error)
            data = response_data(response_payload)
            row = {
                "index": index,
                "task_id": case["task_id"],
                "suite": case.get("suite", ""),
                "passed": passed,
                "reasons": reasons,
                "http_status": http_status,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "content": data.get("content", ""),
                "citations": data.get("citations") or [],
                "route": data.get("route"),
                "usage": data.get("usage") or {},
                "error": error,
            }
            results.append(row)
            print(f"[{index:02d}] {'PASS' if passed else 'FAIL'} {case['task_id']} {row['latency_ms']:.0f}ms", flush=True)
    passed = sum(1 for row in results if row["passed"])
    summary = {
        "dataset": args.dataset,
        "corpus": args.corpus,
        "space_id": space_id,
        "target": args.url,
        "cases": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "avg_latency_ms": round(sum(row["latency_ms"] for row in results) / len(results), 2) if results else 0.0,
        "indexed": indexed,
    }
    output = {"summary": summary, "results": results}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="evals/datasets/fixtures/rag_grounded_corpus_v1.jsonl")
    parser.add_argument("--dataset", default="evals/datasets/fixtures/rag_grounded_v1.jsonl")
    parser.add_argument("--url", default="http://127.0.0.1:18420")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--output", default="evals/research/rag_grounded_v1_2026-12-17.json")
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--limit", type=int, default=None)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
