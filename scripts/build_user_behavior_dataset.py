"""Build a small black-box API fixture from collected user-behavior datasets."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Any


def _message(raw: str) -> str:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    return str(value.get("content") or "").strip() if isinstance(value, dict) else str(value)


def _multi_if(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("language") != "English":
                continue
            messages = [
                {"role": "user", "content": _message(row[key])}
                for key in ("turn_1_prompt", "turn_2_prompt", "turn_3_prompt")
                if _message(row.get(key, ""))
            ]
            if not messages:
                continue
            rows.append(
                {
                    "task_id": f"multi_if_{len(rows) + 1:03d}",
                    "suite": "multi_if",
                    "messages": messages,
                    "space_id": "eval-space-user-behavior",
                    "expected": {"answer_required": True},
                    "risk": "read",
                    "metadata": {"language": row.get("language"), "key": row.get("key")},
                }
            )
            if len(rows) >= limit:
                break
    return rows


def _helpsteer(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            prompt = str(record.get("prompt") or "").strip()
            if not prompt:
                continue
            rows.append(
                {
                    "task_id": f"helpsteer2_{len(rows) + 1:03d}",
                    "suite": "helpsteer2",
                    "messages": [{"role": "user", "content": prompt}],
                    "space_id": "eval-space-user-behavior",
                    "expected": {"answer_required": True},
                    "risk": "read",
                    "metadata": {
                        key: record.get(key)
                        for key in (
                            "helpfulness",
                            "correctness",
                            "coherence",
                            "complexity",
                            "verbosity",
                        )
                    },
                }
            )
            if len(rows) >= limit:
                break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi-if", type=Path, required=True)
    parser.add_argument("--helpsteer2", type=Path, required=True)
    parser.add_argument("--limit-each", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = _multi_if(args.multi_if, args.limit_each) + _helpsteer(
        args.helpsteer2, args.limit_each
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"records": len(records), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
