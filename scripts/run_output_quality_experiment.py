"""Run the FE-shaped output-quality dataset against the local AI service."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import httpx


def text_of(response: dict[str, Any]) -> str:
    blocks = response.get("blocks") or []
    return "\n".join(str(block.get("content", "")) for block in blocks if isinstance(block, dict)).strip()


def percentile(values: list[float], fraction: float) -> float:
    """Return a nearest-rank percentile for a non-empty or empty sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * fraction + 0.999999) - 1))
    return round(ordered[index], 2)


def usage_of(response: dict[str, Any]) -> dict[str, int]:
    """Read normalized token usage from either response data or metadata."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        usage = response.get("meta", {}).get("usage") if isinstance(response.get("meta"), dict) else {}
    if not isinstance(usage, dict):
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    input_tokens = max(0, int(usage.get("input_tokens") or 0))
    output_tokens = max(0, int(usage.get("output_tokens") or 0))
    total_tokens = max(0, int(usage.get("total_tokens") or input_tokens + output_tokens))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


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
    expected_kinds = expected.get("kind_any") or [expected.get("kind")]
    if response.get("kind") not in expected_kinds:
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
    for alternatives in expected.get("must_include_any", []):
        options = alternatives if isinstance(alternatives, list) else [alternatives]
        if not any(str(option).lower() in lower for option in options):
            dimensions["functional"] = False
            reasons.append(f"missing_any:{'|'.join(str(option) for option in options)}")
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


async def run_case(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    key: str,
    case: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    async with sem:
        request = case["request"]
        task_family = str(case.get("task_family") or "")
        requested_space = request.get("spaceId")
        if task_family == "grounded_qa":
            requested_space = f"eval-output-quality-{case['case_id']}"
        elif request.get("stateless", True):
            requested_space = f"eval-output-quality-{case['case_id']}"
        payload = {
            "messages": request["messages"],
            "space_id": requested_space or "eval-output-quality",
            "space_type": request.get("spaceType", "personal"),
            "chat_id": request.get("chatId"),
            "stateless": request.get("stateless", True),
            "context": request.get("context", {}),
        }
        if task_family == "grounded_qa":
            payload["context"] = {
                **dict(request.get("context", {})),
                "grounding_required": True,
                "evidence_scope": "attached",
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
        usage = usage_of(response if isinstance(response, dict) else {})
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
            "route": response.get("route"),
            "outcome": response.get("outcome"),
            "stance": response.get("stance"),
            "citations_count": len(response.get("citations") or []) if isinstance(response, dict) else 0,
            "summary_non_empty": bool(str(response.get("summary") or "").strip()),
            "stateless": response.get("stateless"),
            "answer": text_of(response),
            "latency_ms": elapsed,
            **usage,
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
    latencies = [float(result["latency_ms"]) for result in results]
    input_tokens = sum(int(result["input_tokens"]) for result in results)
    output_tokens = sum(int(result["output_tokens"]) for result in results)
    total_tokens = sum(int(result["total_tokens"]) for result in results)
    estimated_cost = (
        input_tokens * args.input_price_per_million / 1_000_000
        + output_tokens * args.output_price_per_million / 1_000_000
    )
    summary = {
        "dataset": args.dataset,
        "target": args.url,
        "cases": len(results),
        "passed": sum(result["passed"] for result in results),
        "pass_rate": round(sum(result["passed"] for result in results) / len(results), 4),
        "dimension_pass_rates": {name: round(sum(result["dimensions"][name] for result in results) / len(results), 4) for name in ("contract", "functional", "grounding", "metadata")},
        "failure_reasons": dict(Counter(reason for result in results for reason in result["reasons"])),
        "latency_ms": {
            "avg": round(mean(latencies), 2) if latencies else 0.0,
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
            "total": total_tokens,
        },
        "cost": {
            "input_price_per_million": args.input_price_per_million,
            "output_price_per_million": args.output_price_per_million,
            "estimated_usd": round(estimated_cost, 8),
            "estimated_usd_per_case": round(estimated_cost / len(results), 8) if results else 0.0,
        },
    }
    output = {"summary": summary, "results": results}
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] == summary["cases"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evals/datasets/output_quality_v1.jsonl")
    parser.add_argument("--output", default=".evals-runtime/output_quality_v1_live.json")
    parser.add_argument("--url", default="http://127.0.0.1:18420")
    parser.add_argument("--internal-key", required=True)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--input-price-per-million", type=float, default=0.0)
    parser.add_argument("--output-price-per-million", type=float, default=0.0)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
