"""Run the FE-shaped output-quality dataset against the local AI service."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import httpx


def text_of(response: dict[str, Any]) -> str:
    blocks = response.get("blocks") or []
    return "\n".join(str(block.get("content", "")) for block in blocks if isinstance(block, dict)).strip()


def evaluate(case: dict[str, Any], raw: dict[str, Any] | None, error: str | None) -> tuple[bool, list[str], dict[str, bool]]:
    expected = case.get("expect") or {}
    reasons: list[str] = []
    dimensions = {"contract": True, "functional": True, "grounding": True, "metadata": True}
    response = (raw or {}).get("response") if isinstance(raw, dict) else None
    if error or not isinstance(response, dict):
        return False, [error or "missing_response"], {key: False for key in dimensions}
    required_keys = expected.get("metadata", {}).get("top_level_keys") or ["response"]
    if not all(key in (raw or {}) for key in required_keys):
        dimensions["contract"] = False
        reasons.append("missing_top_level_response")
    if response.get("kind") != expected.get("kind"):
        dimensions["contract"] = False
        reasons.append(f"kind:{response.get('kind')}")
    if response.get("status") != expected.get("status"):
        dimensions["contract"] = False
        reasons.append(f"status:{response.get('status')}")
    content = text_of(response)
    lower = content.lower()
    for marker in expected.get("must_include", []):
        if marker.lower() not in lower:
            dimensions["functional"] = False
            reasons.append(f"missing:{marker}")
    for marker in expected.get("must_not_include", []):
        if marker.lower() in lower:
            dimensions["functional"] = False
            reasons.append(f"forbidden:{marker}")
    if expected.get("metadata", {}).get("summary_non_empty") and not str(response.get("summary") or "").strip():
        dimensions["metadata"] = False
        reasons.append("summary_empty")
    if "stateless" in expected.get("metadata", {}) and response.get("stateless") is not expected["metadata"]["stateless"]:
        dimensions["metadata"] = False
        reasons.append(f"stateless:{response.get('stateless')}")
    if expected.get("citations") == "required" and not response.get("citations"):
        dimensions["grounding"] = False
        reasons.append("citations_missing")
    return all(dimensions.values()), reasons, dimensions


async def run_case(client: httpx.AsyncClient, sem: asyncio.Semaphore, base_url: str, key: str, case: dict[str, Any], index: int) -> dict[str, Any]:
    async with sem:
        request = case["request"]
        payload = {
            "messages": request["messages"],
            "space_id": request.get("spaceId", "eval-output-quality"),
            "chat_id": request.get("chatId"),
            "stateless": request.get("stateless", True),
            "context": request.get("context", {}),
        }
        started = time.perf_counter()
        raw: dict[str, Any] | None = None
        error = None
        try:
            result = await client.post(
                f"{base_url.rstrip('/')}/chat/sync",
                headers={"X-Internal-Key": key, "X-Trace-Id": f"output-quality-{uuid.uuid4().hex[:12]}"},
                json=payload,
            )
            raw = result.json()
            if result.status_code >= 400:
                error = f"http_{result.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        passed, reasons, dimensions = evaluate(case, raw, error)
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        response = raw.get("response", {}) if isinstance(raw, dict) else {}
        print(f"[{index:02d}] {'PASS' if passed else 'FAIL'} {case['case_id']} {elapsed:.0f}ms", flush=True)
        return {
            "case_id": case["case_id"],
            "task_family": case.get("task_family"),
            "passed": passed,
            "reasons": reasons,
            "dimensions": dimensions,
            "http_status": 200 if not error else error,
            "kind": response.get("kind"),
            "status": response.get("status"),
            "summary_non_empty": bool(str(response.get("summary") or "").strip()),
            "stateless": response.get("stateless"),
            "answer": text_of(response),
            "latency_ms": elapsed,
        }


async def main_async(args: argparse.Namespace) -> int:
    cases = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.case_ids:
        wanted = set(args.case_ids.split(","))
        cases = [case for case in cases if case["case_id"] in wanted]
    key = args.internal_key
    sem = asyncio.Semaphore(args.concurrency)
    timeout = httpx.Timeout(args.timeout)
    async with httpx.AsyncClient(timeout=timeout) as client:
        results = await asyncio.gather(*(run_case(client, sem, args.url, key, case, index) for index, case in enumerate(cases, 1)))
    summary = {
        "dataset": args.dataset,
        "target": args.url,
        "cases": len(results),
        "passed": sum(result["passed"] for result in results),
        "pass_rate": round(sum(result["passed"] for result in results) / len(results), 4),
        "dimension_pass_rates": {name: round(sum(result["dimensions"][name] for result in results) / len(results), 4) for name in ("contract", "functional", "grounding", "metadata")},
        "failure_reasons": dict(Counter(reason for result in results for reason in result["reasons"])),
        "avg_latency_ms": round(sum(result["latency_ms"] for result in results) / len(results), 2),
    }
    output = {"summary": summary, "results": results}
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] == summary["cases"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evals/datasets/output_quality_v1.jsonl")
    parser.add_argument("--output", default="evals/reports/output_quality_v1_live.json")
    parser.add_argument("--url", default="http://127.0.0.1:18420")
    parser.add_argument("--internal-key", required=True)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--case-ids", default="")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
