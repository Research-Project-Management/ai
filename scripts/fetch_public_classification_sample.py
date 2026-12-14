"""Fetch small, auditable public classification samples via the HF datasets API."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import requests


def _fetch_rows(source: dict[str, object]) -> dict[str, object]:
    query = urlencode(
        {
            "dataset": source["dataset"],
            "config": source["config"],
            "split": source["split"],
            "offset": source.get("offset", 0),
            "length": source["max_rows"],
        }
    )
    response = requests.get(
        f"https://datasets-server.huggingface.co/rows?{query}",
        headers={"User-Agent": "flux-classification-eval/1.0"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "evals" / "public_sources.json").read_text(encoding="utf-8"))
    output_dir = root / "evals" / "public_samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for source in manifest:
        payload = _fetch_rows(source)
        dataset = str(source["dataset"]).replace("/", "__")
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(body).hexdigest()
        output = output_dir / f"{dataset}__{source['split']}.json"
        output.write_bytes(body)
        records.append(
            {
                **source,
                "retrieved_at": datetime.now(UTC).isoformat(),
                "sha256": digest,
                "row_count": len(payload.get("rows", [])),
                "artifact": str(output.relative_to(root)).replace("\\", "/"),
            }
        )
    (root / "evals" / "public_manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(records, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
