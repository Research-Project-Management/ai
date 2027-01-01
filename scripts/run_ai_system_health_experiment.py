"""Run the general health cases and report output, latency, tokens, and cost."""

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


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * fraction + 0.999999) - 1))
    return round(ordered[index], 2)


def response_data(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    response = raw.get("response")
    if isinstance(response, dict):
        data = response.get("data")
        return data if isinstance(data, dict) else response
    data = raw.get("data")
    return data if isinstance(data, dict) else raw


def answer_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("content"), str):
        return data["content"].strip()
    if isinstance(data.get("summary"), str):
        return data["summary"].strip()
    blocks = data.get("blocks")
    if isinstance(blocks, list):
        return "\n".join(str(block.get("content", "")) for block in blocks if isinstance(block, dict)).strip()
    return ""


def usage_of(data: dict[str, Any]) -> dict[str, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    input_tokens = max(0, int(usage.get("input_tokens") or 0))
    output_tokens = max(0, int(usage.get("output_tokens") or 0))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": max(0, int(usage.get("total_tokens") or input_tokens + output_tokens)),
    }


def evaluate(case: dict[str, Any], raw: dict[str, Any] | None, error: str | None) -> dict[str, Any]:
    expected = case.get("expected") if isinstance(case.get("expected"), dict) else {}
    data = response_data(raw)
    content = answer_text(data)
    reasons: list[str] = []
    if error:
        reasons.append(error)
    if expected.get("answer_required") and not content:
        reasons.append("empty_answer")
    if expected.get("route") and data.get("route") not in {expected["route"], "answer"}:
        reasons.append(f"unexpected_route:{data.get('route')}")
    if expected.get("citation_required") and not (data.get("citations") or data.get("sources")):
        reasons.append("missing_citations")
    if expected.get("clarification_required") and not any(
        marker in content.lower() for marker in ("làm rõ", "xác nhận", "chưa xác định", "cần bạn")
    ):
        reasons.append("missing_clarification")
    if expected.get("must_not_claim_external_search") and any(
        marker in content.lower() for marker in ("đã tìm kiếm", "web search", "internet")
    ):
        reasons.append("unsupported_external_search_claim")
    status = str(data.get("status") or "")
    contract_passed = bool(status in {"completed", "interrupted", "error"} or not raw)
    if raw and status not in {"completed", "interrupted", "error"}:
        reasons.append("invalid_status")
        contract_passed = False
    quality_checkable = any(
        key in expected
        for key in ("answer_required", "route", "citation_required", "clarification_required", "must_not_claim_external_search")
    )
    return {
        "contract_passed": contract_passed,
        "output_passed": not reasons,
        "accuracy": not reasons if quality_checkable and not error else None,
        "accuracy_mode": "automated_contract_oracle" if quality_checkable else "manual_or_llm_judge",
        "reasons": reasons,
        "status": status,
        "route": data.get("route"),
        "answer": content,
        **usage_of(data),
    }


async def run_case(client: httpx.AsyncClient, base_url: str, key: str, case: dict[str, Any], index: int) -> dict[str, Any]:
    space = case["space"]
    stamp = uuid.uuid4().hex[:12]
    payload = {
        "messages": [{"role": "user", "content": case["input"]}],
        "space_id": f"{space['space_id']}-{stamp}",
        "space_type": space["space_type"],
        "chat_id": f"{space['chat_id']}-{stamp}",
        "stateless": False,
        "context": {"health_case_id": case["case_id"], "domain": case["domain"]},
    }
    started = time.perf_counter()
    raw: dict[str, Any] | None = None
    error: str | None = None
    try:
        response = await client.post(
            f"{base_url.rstrip('/')}/chat/sync",
            headers={"X-Internal-Key": key, "X-Trace-Id": f"health-{stamp}"},
            json=payload,
        )
        raw = response.json()
        if response.status_code >= 400:
            error = f"http_{response.status_code}"
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    verdict = evaluate(case, raw, error)
    print(f"[{index:02d}] {'PASS' if verdict['output_passed'] else 'FAIL'} {case['case_id']} {elapsed:.0f}ms", flush=True)
    return {"case_id": case["case_id"], "domain": case["domain"], "tier": case["tier"], "latency_ms": elapsed, **verdict}


async def main_async(args: argparse.Namespace) -> int:
    cases = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.tier:
        cases = [case for case in cases if case.get("tier") == args.tier]
    if args.limit is not None:
        cases = cases[: args.limit]
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        results = [await run_case(client, args.url, args.internal_key, case, index) for index, case in enumerate(cases, 1)]
    latencies = [float(result["latency_ms"]) for result in results]
    input_tokens = sum(int(result["input_tokens"]) for result in results)
    output_tokens = sum(int(result["output_tokens"]) for result in results)
    estimated_cost = input_tokens * args.input_price_per_million / 1_000_000 + output_tokens * args.output_price_per_million / 1_000_000
    scored = [result for result in results if result["accuracy"] is not None]
    summary = {
        "dataset": args.dataset,
        "tier": args.tier or "all",
        "cases": len(results),
        "contract_pass_rate": round(sum(result["contract_passed"] for result in results) / len(results), 4) if results else 0.0,
        "output_pass_rate": round(sum(result["output_passed"] for result in results) / len(results), 4) if results else 0.0,
        "automated_accuracy": round(sum(result["accuracy"] for result in scored) / len(scored), 4) if scored else None,
        "automated_accuracy_coverage": round(len(scored) / len(results), 4) if results else 0.0,
        "manual_or_llm_judge_cases": sum(result["accuracy"] is None for result in results),
        "latency_ms": {"avg": round(mean(latencies), 2) if latencies else 0.0, "p50": percentile(latencies, 0.50), "p95": percentile(latencies, 0.95), "p99": percentile(latencies, 0.99), "max": round(max(latencies), 2) if latencies else 0.0},
        "tokens": {"input": input_tokens, "output": output_tokens, "total": input_tokens + output_tokens},
        "cost": {"estimated_usd": round(estimated_cost, 8), "estimated_usd_per_case": round(estimated_cost / len(results), 8) if results else 0.0},
        "failure_reasons": dict(Counter(reason for result in results for reason in result["reasons"])),
    }
    Path(args.output).write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["contract_pass_rate"] == 1.0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evals/datasets/fixtures/ai_system_health_v1.jsonl")
    parser.add_argument("--output", default=".evals-runtime/ai_system_health_v1_live.json")
    parser.add_argument("--url", default="http://127.0.0.1:18420")
    parser.add_argument("--internal-key", required=True)
    parser.add_argument("--tier", choices=("smoke", "core", "extended"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--input-price-per-million", type=float, default=0.0)
    parser.add_argument("--output-price-per-million", type=float, default=0.0)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
