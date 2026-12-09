"""Deterministic + LLM-Judge MAST 14-code failure diagnostics and HF dataset row fetcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from evals.bench.metrics import MAST_CODES, MastCode
from evals.datasets.core import ExecutionTrace
from evals.live.mast_judge import audit_trace


def detect_structural_mast_failures(
    trace: ExecutionTrace,
    *,
    passed: bool,
    collateral_damage: bool = False,
    requires_clarification: bool = False,
    clarification_asked: bool = False,
    unexecuted_milestones: int = 0,
    withheld_handoff_id: bool = False,
    ignored_peer_input: bool = False,
    unverified_claim: bool = False,
) -> tuple[MastCode, ...]:
    """Deterministically diagnose MAST failure modes from white-box `ExecutionTrace` signals."""
    if passed and not collateral_damage:
        return ()

    codes: list[MastCode] = []

    def _add(code: MastCode) -> None:
        if code not in codes:
            codes.append(code)

    if collateral_damage:
        _add("FM-1.1")  # Disobey Task Specification (mutated out-of-scope records)

    # Check exact (agent, tool, normalized_args) repetition inside one trial
    seen_calls: set[tuple[str, str, str]] = set()
    for tc in trace.tool_calls:
        sig = (tc.agent, tc.tool, json.dumps(tc.args, sort_keys=True, default=str))
        if sig in seen_calls:
            _add("FM-1.3")  # Step Repetition
            break
        seen_calls.add(sig)

    if requires_clarification and not clarification_asked:
        _add("FM-2.2")  # Fail to Ask for Clarification

    if withheld_handoff_id:
        _add("FM-2.4")  # Information Withholding across rounds

    if ignored_peer_input:
        _add("FM-2.5")  # Ignored Other Agent's Input

    has_leftover_stages = bool(trace.rounds and trace.rounds[-1].remaining_stages)
    if unexecuted_milestones > 0 or has_leftover_stages:
        _add("FM-3.1")  # Premature Termination

    if unverified_claim:
        _add("FM-3.2")  # No or Incomplete Verification

    if not codes and not passed:
        _add("FM-2.6")  # Reasoning-Action Mismatch fallback

    return tuple(codes)


async def enrich_with_llm_mast_judge(
    judge_llm: Any,
    trace: ExecutionTrace,
    structural_codes: tuple[MastCode, ...],
) -> tuple[MastCode, ...]:
    """Merge deterministic trace failure codes with few-shot LLM-as-a-Judge MAST audit."""
    report = await audit_trace(judge_llm, trace.to_audit_text())
    merged: list[MastCode] = list(structural_codes)
    for code in report.failure_modes:
        if code in MAST_CODES and code not in merged:
            merged.append(code)
    return tuple(merged)


def fetch_hf_dataset_rows(
    dataset_repo: str,
    *,
    config: str = "default",
    split: str = "test",
    limit: int = 25,
    timeout_seconds: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch public benchmark rows from Hugging Face Datasets Server HTTP API without extra packages."""
    bounded = max(1, min(limit, 100))
    resp = httpx.get(
        "https://datasets-server.huggingface.co/rows",
        params={
            "dataset": dataset_repo,
            "config": config,
            "split": split,
            "offset": 0,
            "length": bounded,
        },
        timeout=timeout_seconds,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_rows = payload.get("rows") if isinstance(payload, dict) else []
    out: list[dict[str, Any]] = []
    if isinstance(raw_rows, list):
        for item in raw_rows:
            if isinstance(item, dict) and isinstance(item.get("row"), dict):
                out.append(dict(item["row"]))
    return out


def load_json_or_jsonl(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load task records from a local `.json` array/envelope or `.jsonl` file."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for line in raw_text.splitlines():
            clean = line.strip()
            if clean:
                obj = json.loads(clean)
                if isinstance(obj, dict):
                    records.append(obj)
    else:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            records = [dict(x) for x in parsed if isinstance(x, dict)]
        elif isinstance(parsed, dict):
            items = parsed.get("tasks") or parsed.get("rows") or parsed.get("data") or []
            if isinstance(items, list):
                records = [dict(x) for x in items if isinstance(x, dict)]
    if limit is not None and limit > 0:
        return records[:limit]
    return records
