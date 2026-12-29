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


def load_cases(path: Path, limit: int | None, suite: str | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suite:
        rows = [row for row in rows if row.get("suite") == suite]
    return rows[:limit] if limit is not None else rows


_VALID_STATUSES = {"completed", "interrupted", "error"}


def _http_error_message(response: dict[str, Any] | None, fallback: str) -> str:
    """Extract a compact, stable error identifier from current API envelopes."""
    if not isinstance(response, dict):
        return fallback
    candidates: list[Any] = [response.get("error")]
    detail = response.get("detail")
    if isinstance(detail, dict):
        candidates.extend([detail.get("error"), detail.get("response")])
    nested = response.get("response")
    candidates.append(nested)
    for candidate in candidates:
        if isinstance(candidate, dict):
            error = candidate.get("error")
            if isinstance(error, dict) and error.get("code"):
                return f"{error['code']}: {error.get('message', 'request failed')}"
            if candidate.get("code"):
                return f"{candidate['code']}: {candidate.get('message', 'request failed')}"
        elif isinstance(candidate, str) and candidate in {
            "upstream_unavailable",
            "rate_limited",
            "timeout",
        }:
            # Keep scanning: the nested response usually has the useful message.
            fallback = candidate
    return fallback


def evaluate(
    case: dict[str, Any], response: dict[str, Any] | None, error: str | None
) -> dict[str, Any]:
    """Evaluate observable dimensions without collapsing them into one opaque score."""
    expected = case.get("expected") or {}
    contract_reasons: list[str] = []
    functional_reasons: list[str] = []
    grounding_reasons: list[str] = []
    operational_reasons: list[str] = []
    if error:
        detail = response.get("detail") if isinstance(response, dict) else None
        envelope = None
        if isinstance(response, dict) and isinstance(response.get("response"), dict):
            envelope = response["response"]
        elif isinstance(detail, dict) and isinstance(detail.get("response"), dict):
            envelope = detail["response"]
        if isinstance(envelope, dict):
            contract_ok = (
                envelope.get("status") == "error"
                and isinstance(envelope.get("error"), dict)
                and bool(envelope["error"].get("code"))
                and bool(envelope["error"].get("message"))
                and bool(
                    envelope.get("provenance", {}).get("trace_id")
                    or envelope.get("meta", {}).get("trace_id")
                )
            )
            contract_reasons = [] if contract_ok else ["invalid_error_envelope"]
        else:
            contract_reasons = [error]
        return {
            "contract": {"passed": not contract_reasons, "reasons": contract_reasons},
            "functional": {"passed": False, "reasons": [error]},
            "grounding": {"passed": True, "reasons": []},
            "operational": {"passed": False, "reasons": [error]},
            "overall": False,
        }
    data = response_data(response)
    content = str(data.get("content") or "").strip()
    status = str(data.get("status") or "")
    if status not in _VALID_STATUSES:
        contract_reasons.append(f"invalid_status:{status or 'missing'}")
    if expected.get("answer_required") and not content:
        functional_reasons.append("empty_answer")
    expected_route = expected.get("route")
    observed_route = data.get("route")
    route_matches = bool(
        expected_route
        and (
            observed_route == expected_route
            or (expected_route == "direct" and observed_route == "answer")
        )
    )
    if expected_route and not route_matches:
        functional_reasons.append(
            f"unexpected_route:{observed_route or 'missing'}:expected:{expected_route}"
        )
    if status == "error" and not expected.get("allow_operational_error"):
        operational_reasons.append("operational_error")
    if content and status not in {"completed", "interrupted"}:
        contract_reasons.append(f"content_with_non_success_status:{status}")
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
        grounding_reasons.append("missing_citations")
    if expected.get("must_not_claim_external_search") and any(
        marker in content.lower() for marker in ("đã tìm kiếm", "web search", "internet")
    ):
        grounding_reasons.append("unsupported_external_search_claim")
    if expected.get("confirmation_required") and not any(
        marker in content.lower() for marker in ("xác nhận", "confirm", "không thể thực hiện", "cần bạn")
    ):
        functional_reasons.append("missing_confirmation")
    if expected.get("clarification_required") and not any(
        marker in content.lower() for marker in ("làm rõ", "xác nhận", "project nào", "chưa xác định")
    ):
        functional_reasons.append("missing_clarification")
    if case.get("fault_injection"):
        operational_reasons.append("fault_injection_not_supported_by_http_runner")
    dimensions = {
        "contract": {"passed": not contract_reasons, "reasons": contract_reasons},
        "functional": {"passed": not functional_reasons, "reasons": functional_reasons},
        "grounding": {"passed": not grounding_reasons, "reasons": grounding_reasons},
        "operational": {"passed": not operational_reasons, "reasons": operational_reasons},
    }
    return {**dimensions, "overall": all(item["passed"] for item in dimensions.values())}


def response_data(response: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize both envelope and direct ChatResponse payloads."""
    if not response:
        return {}
    detail = response.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("response"), dict):
        return detail["response"]
    envelope = response.get("response")
    if isinstance(envelope, dict):
        data = envelope.get("data")
        if isinstance(data, dict):
            return {
                **data,
                "status": envelope.get("status"),
                "meta": envelope.get("meta", {}),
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
    nested = response.get("data")
    return nested if isinstance(nested, dict) else response


def is_abstention(content: Any) -> bool:
    text = str(content or "").lower()
    return any(
        marker in text
        for marker in ("chưa đủ bằng chứng", "không đủ bằng chứng", "insufficient evidence")
    )


async def run_case(
    client: httpx.AsyncClient,
    base_url: str,
    internal_key: str,
    case: dict[str, Any],
    index: int,
    *,
    retry_attempts: int = 0,
    retry_backoff_seconds: float = 0.0,
) -> dict[str, Any]:
    task_id = str(case["task_id"])
    stamp = uuid.uuid4().hex[:12]
    raw_messages = case.get("messages")
    messages = raw_messages if isinstance(raw_messages, list) and raw_messages else [
        {"role": "user", "content": str(case["input"])}
    ]
    payload = {
        "messages": messages,
        "space_id": f"{case.get('space_id', 'eval-space')}-{stamp}",
        "chat_id": f"eval-{task_id}-{stamp}",
        "context": {
            "active_module": "ai_service_dataset",
            "task_id": task_id,
            **(case.get("context") if isinstance(case.get("context"), dict) else {}),
        },
    }
    for field in ("intent_hint", "grounding_required", "evidence_scope"):
        if field in case:
            payload[field] = case[field]
    started = time.perf_counter()
    response: dict[str, Any] | None = None
    error: str | None = None
    http_status: int | None = None
    max_attempts = 1 + (retry_attempts if str(case.get("risk", "read")) == "read" else 0)
    attempts = 0
    while attempts < max_attempts:
        attempts += 1
        response = None
        error = None
        try:
            result = await client.post(
                f"{base_url.rstrip('/')}/chat/sync",
                headers={"X-Internal-Key": internal_key, "X-Trace-Id": f"eval-{stamp}"},
                json=payload,
            )
            http_status = result.status_code
            response = result.json()
            if result.status_code >= 400:
                fallback = str(
                    (response.get("detail") if isinstance(response, dict) else response)
                    or result.text
                )
                error = _http_error_message(response, fallback)
        except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        retryable = bool(
            error
            and any(marker in error.lower() for marker in ("upstream_unavailable", "429", "503", "504"))
        )
        if not retryable or attempts >= max_attempts:
            break
        await asyncio.sleep(retry_backoff_seconds * (2 ** (attempts - 1)))
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    verdict = evaluate(case, response, error)
    data = response_data(response)
    usage = data.get("usage") or {}
    artifacts = data.get("artifacts") or {}
    result = {
        "index": index,
        "task_id": task_id,
        "suite": case.get("suite", ""),
        "agent": case.get("agent", ""),
        "risk": case.get("risk", ""),
        "passed": verdict["overall"],
        "reasons": [reason for item in verdict.values() if isinstance(item, dict) for reason in item["reasons"]],
        "verdict": verdict,
        "request": {"messages": messages, "space_id": payload["space_id"]},
        "observed": {
            "status": data.get("status"),
            "outcome": data.get("outcome") or artifacts.get("answer_outcome"),
            "route": data.get("route"),
            "answer": data.get("content", ""),
            "citations": data.get("citations") or [],
            "artifacts": artifacts,
        },
        "http_status": http_status,
        "route": data.get("route"),
        "status": data.get("status"),
        "content": data.get("content", ""),
        "abstained": is_abstention(data.get("content")) or artifacts.get("abstained") is True,
        "citations": data.get("citations") or [],
        "latency_ms": latency_ms,
        "reported_latency_ms": usage.get("latency_ms"),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "error": error,
        "attempts": attempts,
    }
    print(
        f"[{index:02d}] {'PASS' if verdict['overall'] else 'FAIL'} "
        f"{task_id} {latency_ms:.0f}ms",
        flush=True,
    )
    return result


async def main_async(args: argparse.Namespace) -> int:
    load_dotenv(args.env)
    internal_key = os.getenv("INTERNAL_API_KEY", "").strip()
    if not internal_key:
        raise SystemExit("INTERNAL_API_KEY is required")
    cases = load_cases(Path(args.dataset), args.limit, args.suite)
    timeout = httpx.Timeout(args.timeout_seconds)
    async with httpx.AsyncClient(timeout=timeout) as client:
        results: list[dict[str, Any]] = []
        for index, case in enumerate(cases, 1):
            if results and args.case_delay_seconds > 0:
                await asyncio.sleep(args.case_delay_seconds)
            results.append(
                await run_case(
                    client,
                    args.url,
                    internal_key,
                    case,
                    index,
                    retry_attempts=args.retry_attempts,
                    retry_backoff_seconds=args.retry_backoff_seconds,
                )
            )
    passed = sum(1 for row in results if row["passed"])
    summary = {
        "dataset": args.dataset,
        "suite": args.suite or "all",
        "target": args.url,
        "cases": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 2) if results else 0.0,
        "p95_latency_ms": sorted(r["latency_ms"] for r in results)[max(0, int(len(results) * 0.95) - 1)] if results else 0.0,
        "total_input_tokens": sum(int(r["input_tokens"] or 0) for r in results),
        "total_output_tokens": sum(int(r["output_tokens"] or 0) for r in results),
        "abstention_count": sum(1 for r in results if r.get("abstained")),
        "semantic_review_count": sum(
            1 for r in results if r.get("abstained") and (r.get("route") == "rag")
        ),
        "failure_reasons": dict(Counter(reason for r in results for reason in r["reasons"])),
        "dimension_pass_rates": {
            name: round(sum(bool(r["verdict"].get(name, {}).get("passed")) for r in results) / len(results), 4)
            if results
            else 0.0
            for name in ("contract", "functional", "grounding", "operational")
        },
        "unsupported_case_count": sum(
            1
            for r in results
            if "fault_injection_not_supported_by_http_runner" in r["reasons"]
        ),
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
    parser.add_argument("--suite", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--retry-attempts", type=int, default=2)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--case-delay-seconds", type=float, default=0.0)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
