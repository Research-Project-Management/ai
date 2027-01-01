"""Measure real background-run acceptance, TTFT, terminal latency, and cost."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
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


def usage_of(data: dict[str, Any]) -> tuple[int, int]:
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


async def run_case(
    client: httpx.AsyncClient,
    base_url: str,
    key: str,
    case: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    space = case["space"]
    stamp = uuid.uuid4().hex[:12]
    chat_id = f"{space['chat_id']}-{stamp}"
    space_id = f"{space['space_id']}-{stamp}"
    payload = {
        "messages": [{"role": "user", "content": case["input"]}],
        "space_id": space_id,
        "space_type": space["space_type"],
        "chat_id": chat_id,
        "stateless": False,
        "context": {"stream_case_id": case["case_id"]},
    }
    headers = {"X-Internal-Key": key, "X-Trace-Id": f"stream-{stamp}"}
    started = time.perf_counter()
    accepted = await client.post(f"{base_url.rstrip('/')}/threads/{chat_id}/runs", headers=headers, json=payload)
    accepted_ms = round((time.perf_counter() - started) * 1000, 2)
    if accepted.status_code >= 400:
        return {"case_id": case["case_id"], "accepted": False, "status": accepted.status_code, "accepted_ms": accepted_ms}

    first_event_ms: float | None = None
    terminal_ms: float | None = None
    event_count = 0
    terminal_event = ""
    usage: dict[str, Any] = {}
    async with client.stream(
        "GET",
        f"{base_url.rstrip('/')}/threads/{chat_id}/events",
        params={"space_id": space_id, "after_seq": 0},
        headers=headers,
    ) as stream:
        event_name = ""
        async for line in stream.aiter_lines():
            if line.startswith("event:"):
                event_name = line.partition(":")[2].strip()
            elif line.startswith("data:"):
                event_count += 1
                if first_event_ms is None:
                    first_event_ms = round((time.perf_counter() - started) * 1000, 2)
                try:
                    data = json.loads(line.partition(":")[2].strip())
                except json.JSONDecodeError:
                    data = {}
                if isinstance(data, dict):
                    usage.update(data.get("usage") if isinstance(data.get("usage"), dict) else {})
                if event_name in {"run.finished", "run.completed", "run.error", "run.cancelled", "run.interrupted"}:
                    terminal_event = event_name
                    terminal_ms = round((time.perf_counter() - started) * 1000, 2)
                    break
    input_tokens, output_tokens = usage_of({"usage": usage})
    result = {
        "case_id": case["case_id"],
        "accepted": True,
        "status": accepted.status_code,
        "accepted_ms": accepted_ms,
        "ttft_ms": first_event_ms,
        "terminal_ms": terminal_ms,
        "event_count": event_count,
        "terminal_event": terminal_event,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    print(f"[{index:02d}] {case['case_id']} ttft={first_event_ms}ms terminal={terminal_ms}ms", flush=True)
    return result


async def main_async(args: argparse.Namespace) -> int:
    cases = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = [case for case in cases if case.get("tier") == "smoke"][: args.limit]
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        results = [await run_case(client, args.url, args.internal_key, case, index) for index, case in enumerate(cases, 1)]
    ttft = [float(row["ttft_ms"]) for row in results if row.get("ttft_ms") is not None]
    terminal = [float(row["terminal_ms"]) for row in results if row.get("terminal_ms") is not None]
    input_tokens = sum(int(row.get("input_tokens", 0)) for row in results)
    output_tokens = sum(int(row.get("output_tokens", 0)) for row in results)
    cost = input_tokens * args.input_price_per_million / 1_000_000 + output_tokens * args.output_price_per_million / 1_000_000
    summary = {
        "cases": len(results),
        "accepted": sum(bool(row.get("accepted")) for row in results),
        "terminal_events": sum(bool(row.get("terminal_event")) for row in results),
        "ttft_ms": {"avg": round(mean(ttft), 2) if ttft else None, "p50": percentile(ttft, 0.50), "p95": percentile(ttft, 0.95)},
        "terminal_latency_ms": {"avg": round(mean(terminal), 2) if terminal else None, "p50": percentile(terminal, 0.50), "p95": percentile(terminal, 0.95)},
        "tokens": {"input": input_tokens, "output": output_tokens, "total": input_tokens + output_tokens},
        "estimated_usd": round(cost, 8),
    }
    Path(args.output).write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["accepted"] == summary["cases"] and summary["terminal_events"] == summary["cases"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evals/datasets/fixtures/ai_system_health_v1.jsonl")
    parser.add_argument("--output", default=".evals-runtime/ai_stream_experiment.json")
    parser.add_argument("--url", default="http://127.0.0.1:18426")
    parser.add_argument("--internal-key", required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--input-price-per-million", type=float, default=0.15)
    parser.add_argument("--output-price-per-million", type=float, default=0.60)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
