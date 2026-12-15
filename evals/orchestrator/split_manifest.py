"""Build deterministic, leakage-aware splits for Orchestrator benchmark cases."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from .adapters import tau2_cases
from .contracts import OrchestratorCase

_SPLITS = ("train", "dev", "holdout")


def _canonical_request(text: str) -> str:
    return " ".join(text.casefold().split())


def _request_hash(text: str) -> str:
    return hashlib.sha256(_canonical_request(text).encode("utf-8")).hexdigest()


def assign_split(request_hash: str, *, seed: int) -> str:
    """Assign a content group to a stable 70/15/15 split without random state."""
    digest = hashlib.sha256(f"{seed}:{request_hash}".encode("ascii")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "dev"
    return "holdout"


def build_split_manifest(
    cases: Iterable[OrchestratorCase],
    *,
    dataset: str,
    revision: str,
    seed: int = 20261215,
) -> dict[str, object]:
    """Create a machine-readable split manifest with duplicate-request isolation."""
    groups: dict[str, list[OrchestratorCase]] = defaultdict(list)
    for case in cases:
        groups[_request_hash(case.user_request)].append(case)

    split_cases: dict[str, list[dict[str, str]]] = {name: [] for name in _SPLITS}
    for request_hash, grouped in sorted(groups.items()):
        split = assign_split(request_hash, seed=seed)
        for case in sorted(grouped, key=lambda item: item.case_id):
            split_cases[split].append(
                {"case_id": case.case_id, "request_hash": request_hash}
            )

    case_ids = [item["case_id"] for items in split_cases.values() for item in items]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("case_id appears in more than one split")
    hashes_by_split = {
        split: {item["request_hash"] for item in items}
        for split, items in split_cases.items()
    }
    if hashes_by_split["train"] & hashes_by_split["dev"]:
        raise ValueError("request content leakage between train and dev")
    if hashes_by_split["train"] & hashes_by_split["holdout"]:
        raise ValueError("request content leakage between train and holdout")
    if hashes_by_split["dev"] & hashes_by_split["holdout"]:
        raise ValueError("request content leakage between dev and holdout")

    return {
        "artifact": "orchestrator_split_manifest",
        "dataset": dataset,
        "revision": revision,
        "seed": seed,
        "assignment": "sha256(seed:canonical_request_hash) modulo 100; 70/15/15",
        "case_count": len(case_ids),
        "split_counts": {split: len(items) for split, items in split_cases.items()},
        "splits": split_cases,
        "leakage_checks": {
            "unique_case_ids": True,
            "disjoint_request_hashes": True,
            "raw_user_text_stored": False,
        },
    }


def main() -> int:
    cases = tau2_cases(limit_per_domain=10)
    payload = build_split_manifest(
        cases,
        dataset="tau2-bench-text",
        revision="d92229001ad574251e4696545abcae1e74c3edaf",
    )
    output = Path("evals/research/orchestrator_split_manifest_2026-12-15.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
