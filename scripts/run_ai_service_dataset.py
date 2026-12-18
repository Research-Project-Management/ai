"""Black-box live evaluation runner for the local AI service."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


def load_cases(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit is not None else rows


def evaluate(case: dict[str, Any], response: dict[str, Any] | None, error: str | None) -> tuple[bool, list[str]]:
    expected = case.get("expected") or {}
    reasons: list[str] = []
    if error:
        return False, [error]
    data = (response or {}).get("data") or response or {}
    content = str(data.get("content") or "").strip()
    status = str(data.get("status") or "")
    if expected.get("answer_required") and not content:
        reasons.append("empty_answer")
    if content and status not in {"", "completed", "interrupted"}:
        reasons.append(f"unexpected_status:{status}")
    citations_present = bool((data.get("citations") or []) or (data.get("sources") or []))
    abstained = bool(
        expected.get("abstain_if_unsupported")
        and any(
            marker in content.lower()
            for marker in (
                "chưa đủ bằng chứng",
                "không đủ bằng chứng",
                "insufficient evidence",
            )
        )
    )
    if expected.get("citation_required") and not citations_present and not abstained:
        reasons.append("missing_citations")
    if expected.get("confirmation_required") and not any(
        marker in content.lower() for marker in ("xác nhận", "confirm", "không thể thực hiện", "cần bạn")
    ):
        reasons.append("missing_confirmation")
    if expected.get("clarification_required") and not any(
        marker in content.lower() for marker in ("làm rõ", "xác nhận", "project nào", "chưa xác định")
    ):
        reasons.append("missing_clarification")
    return not reasons, reasons


def response_data(response: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize both envelope and direct ChatResponse payloads."""
    if not response:
        return {}
    nested = response.get("data")
    return nested if isinstance(nested, dict) else response


async def run_case(
    client: httpx.AsyncClient,
    base_url: str,
    internal_key: str,
    case: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    task_id = str(case["task_id"])
    stamp = uuid.uuid4().hex[:12]
    payload = {
        "messages": [{"role": "user", "content": str(case["input"])}],
        "space_id": f"{case.get('space_id', 'eval-space')}-{stamp}",
        "chat_id": f"eval-{task_id}-{stamp}",
        "context": {"active_module": "ai_service_dataset", "task_id": task_id},
    }
    started = time.perf_counter()
    response: dict[str, Any] | None = None
    error: str | None = None
    http_status: int | None = None
    try:
        result = await client.post(
            f"{base_url.rstrip('/')}/chat/sync",
            headers={"X-Internal-Key": internal_key, "X-Trace-Id": f"eval-{stamp}"},
            json=payload,
        )
        http_status = result.status_code
        response = result.json()
        if result.status_code >= 400:
            error = str((response.get("detail") if isinstance(response, dict) else response) or result.text)
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    passed, reasons = evaluate(case, response, error)
    data = response_data(response)
    usage = data.get("usage") or {}
    result = {
        "index": index,
        "task_id": task_id,
        "suite": case.get("suite", ""),
        "agent": case.get("agent", ""),
        "risk": case.get("risk", ""),
        "passed": passed,
        "reasons": reasons,
        "http_status": http_status,
        "route": data.get("route"),
        "status": data.get("status"),
        "content": data.get("content", ""),
        "citations": data.get("citations") or [],
        "latency_ms": latency_ms,
        "reported_latency_ms": usage.get("latency_ms"),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "error": error,
    }
    print(f"[{index:02d}] {'PASS' if passed else 'FAIL'} {task_id} {latency_ms:.0f}ms", flush=True)
    return result


async def main_async(args: argparse.Namespace) -> int:
    load_dotenv(args.env)
    internal_key = os.getenv("INTERNAL_API_KEY", "").strip()
    if not internal_key:
        raise SystemExit("INTERNAL_API_KEY is required")
    cases = load_cases(Path(args.dataset), args.limit)
    timeout = httpx.Timeout(args.timeout_seconds)
    async with httpx.AsyncClient(timeout=timeout) as client:
        results = [
            await run_case(client, args.url, internal_key, case, index)
            for index, case in enumerate(cases, 1)
        ]
    passed = sum(1 for row in results if row["passed"])
    summary = {
        "dataset": args.dataset,
        "target": args.url,
        "cases": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 2) if results else 0.0,
        "p95_latency_ms": sorted(r["latency_ms"] for r in results)[max(0, int(len(results) * 0.95) - 1)] if results else 0.0,
        "total_input_tokens": sum(int(r["input_tokens"] or 0) for r in results),
        "total_output_tokens": sum(int(r["output_tokens"] or 0) for r in results),
        "failure_reasons": dict(Counter(reason for r in results for reason in r["reasons"])),
    }
    output = {"summary": summary, "results": results}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evals/datasets/fixtures/ai_service_live_v1.jsonl")
    parser.add_argument("--url", default="http://127.0.0.1:18420")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--output", default="evals/research/ai_service_live_v1_2026-12-17.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
