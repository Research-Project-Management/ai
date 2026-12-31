"""Validate the general AI system health dataset before execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASET = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "fixtures" / "ai_system_health_v1.jsonl"
REQUIRED = {"case_id", "tier", "mode", "domain", "space", "input", "expected", "oracle", "follow_up"}
TIERS = {"smoke", "core", "extended"}
MODES = {"offline", "live", "fault_injection"}
SPACE_TYPES = {"personal", "project"}


def _check_space(value: Any, *, line: int) -> list[str]:
    if not isinstance(value, dict):
        return [f"line {line}: space must be an object"]
    errors: list[str] = []
    for field in ("space_id", "space_type", "chat_id"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            errors.append(f"line {line}: space.{field} must be a non-empty string")
    if value.get("space_type") not in SPACE_TYPES:
        errors.append(f"line {line}: space.space_type must be personal or project")
    if value.get("space_id") in {"personal", "project", "me", "user"}:
        errors.append(f"line {line}: space_id cannot be a space_type or alias")
    return errors


def validate(path: Path = DATASET) -> tuple[int, list[str]]:
    errors: list[str] = []
    seen: set[str] = set()
    rows = 0
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        rows += 1
        try:
            case = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
            continue
        missing = REQUIRED - case.keys()
        if missing:
            errors.append(f"line {line_number}: missing fields: {sorted(missing)}")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"line {line_number}: case_id must be a non-empty string")
        elif case_id in seen:
            errors.append(f"line {line_number}: duplicate case_id: {case_id}")
        else:
            seen.add(case_id)
        if case.get("tier") not in TIERS:
            errors.append(f"line {line_number}: invalid tier: {case.get('tier')!r}")
        if case.get("mode") not in MODES:
            errors.append(f"line {line_number}: invalid mode: {case.get('mode')!r}")
        if not isinstance(case.get("domain"), str) or not case["domain"].strip():
            errors.append(f"line {line_number}: domain must be a non-empty string")
        if not isinstance(case.get("input"), str) or not case["input"].strip():
            errors.append(f"line {line_number}: input must be a non-empty string")
        if not isinstance(case.get("expected"), dict) or not case["expected"]:
            errors.append(f"line {line_number}: expected must be a non-empty object")
        if not isinstance(case.get("oracle"), str) or not case["oracle"].strip():
            errors.append(f"line {line_number}: oracle must be a non-empty string")
        errors.extend(_check_space(case.get("space"), line=line_number))
    return rows, errors


def main() -> int:
    rows, errors = validate()
    print(f"ai_system_health_v1: {rows} cases")
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("schema validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
