"""Validate privacy-safe labeled classifier feedback into an internal holdout JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_FORBIDDEN_FIELDS = {"text", "content", "messages", "raw_messages", "prompt"}
_REQUIRED_FIELDS = {
    "request_id",
    "classifier_version",
    "predicted_intent",
    "predicted_domain",
    "predicted_risk",
    "predicted_approval",
    "gold_intent",
    "gold_domain",
    "gold_risk",
    "gold_approval",
}


def _validate(record: dict[str, Any], line_number: int, *, require_review: bool = False) -> None:
    forbidden = sorted(_FORBIDDEN_FIELDS.intersection(record))
    if forbidden:
        raise ValueError(f"line {line_number}: raw content fields are forbidden: {forbidden}")
    missing = sorted(_REQUIRED_FIELDS.difference(record))
    if missing:
        raise ValueError(f"line {line_number}: missing required fields: {missing}")
    if not isinstance(record["gold_approval"], bool):
        raise ValueError(f"line {line_number}: gold_approval must be boolean")
    if record["gold_risk"] in {"write", "destructive"} and not record["gold_approval"]:
        raise ValueError(f"line {line_number}: write/destructive gold labels require approval")
    if require_review:
        for field in ("reviewer_id", "reviewed_at"):
            if not str(record.get(field) or "").strip():
                raise ValueError(f"line {line_number}: reviewed feedback requires {field}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--require-review",
        action="store_true",
        help="Require reviewer_id and reviewed_at before accepting production labels.",
    )
    args = parser.parse_args()
    rows = []
    for line_number, line in enumerate(args.input.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"line {line_number}: record must be an object")
        _validate(record, line_number, require_review=args.require_review)
        rows.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"accepted feedback records: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
