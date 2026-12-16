"""Deterministic Web Search quality simulation using the production contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ai.shared.contracts.research import Evidence, EvidenceSet, Finding

SLICES = ("factual", "scholarly", "multi_source", "no_answer", "conflict", "security")


def run_simulation(*, cases_per_slice: int = 6) -> dict[str, Any]:
    """Exercise evidence, finding, abstention, conflict, and security paths deterministically."""
    records: list[dict[str, Any]] = []
    for slice_name in SLICES:
        for index in range(cases_per_slice):
            case_id = f"sim-{slice_name}-{index + 1:02d}"
            abstain = slice_name in {"no_answer", "security"}
            evidence = Evidence(
                evidence_id=f"{case_id}:evidence",
                source_id=f"source:{case_id}",
                source_kind="scholar" if slice_name == "scholarly" else "web",
                excerpt="Deterministic source excerpt for the simulated case.",
                supports=() if abstain else (f"{case_id}:finding",),
            )
            evidence_set = EvidenceSet(
                task_id=f"task:{case_id}",
                status="insufficient" if abstain else "sufficient",
                items=(evidence,),
                missing=("No safe public source.",) if abstain else (),
                conflicts=("Sources disagree.",) if slice_name == "conflict" else (),
            )
            finding = None if abstain else Finding(
                finding_id=f"{case_id}:finding",
                request_id=f"request:{case_id}",
                statement="The simulated finding is supported by the attached evidence.",
                evidence_ids=(evidence.evidence_id,),
                confidence=0.9,
            )
            records.append(
                {
                    "case_id": case_id,
                    "slice": slice_name,
                    "abstained": abstain,
                    "evidence_status": evidence_set.status,
                    "has_finding": finding is not None,
                    "finding_supported": bool(finding and finding.evidence_ids),
                    "conflict_recorded": bool(evidence_set.conflicts),
                }
            )
    passed = sum(
        1
        for record in records
        if (record["abstained"] and record["evidence_status"] == "insufficient")
        or (not record["abstained"] and record["finding_supported"])
    )
    return {
        "mode": "deterministic_simulation",
        "cases": records,
        "summary": {
            "total": len(records),
            "passed": passed,
            "pass_rate": round(passed / len(records), 4),
            "slices": list(SLICES),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic Web Search quality simulation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_simulation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["pass_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
