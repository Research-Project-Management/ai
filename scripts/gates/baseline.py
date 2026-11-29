"""SHA-256 syntax-fingerprint baseline engine for Python quality gates."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

BASELINES_DIR = Path(__file__).resolve().parent / "baselines"


@dataclass(frozen=True)
class GateFinding:
    file: str
    line: int
    snippet: str
    message: str


def fingerprint_syntax(snippet: str) -> str:
    """Compute a stable 16-hex-char SHA-256 fingerprint independent of whitespace."""
    normalized = re.sub(r"\s+", " ", snippet.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def load_baseline(gate_name: str) -> dict[str, dict[str, int]]:
    path = BASELINES_DIR / f"{gate_name}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_baseline(gate_name: str, data: dict[str, dict[str, int]]) -> None:
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    path = BASELINES_DIR / f"{gate_name}.json"
    ordered = {k: dict(sorted(v.items())) for k, v in sorted(data.items()) if v}
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


def evaluate_gate(
    gate_name: str,
    findings: list[GateFinding],
    *,
    scoped_files: set[str] | None = None,
    update: bool = False,
    prune: bool = False,
    strict_stale: bool = False,
) -> tuple[list[GateFinding], int, int]:
    """Evaluate findings against baseline.

    Returns (new_violations, baselined_count, stale_count).
    """
    baseline = load_baseline(gate_name)

    if update:
        new_base: dict[str, dict[str, int]] = {}
        for f in findings:
            fp = fingerprint_syntax(f.snippet)
            file_map = new_base.setdefault(f.file, {})
            file_map[fp] = file_map.get(fp, 0) + 1
        save_baseline(gate_name, new_base)
        return [], len(findings), 0

    observed_counts: dict[str, dict[str, int]] = {}
    new_violations: list[GateFinding] = []
    baselined = 0

    for f in findings:
        fp = fingerprint_syntax(f.snippet)
        file_obs = observed_counts.setdefault(f.file, {})
        idx = file_obs.get(fp, 0)
        file_obs[fp] = idx + 1
        allowed = baseline.get(f.file, {}).get(fp, 0)
        if idx < allowed:
            baselined += 1
        else:
            new_violations.append(f)

    stale = 0
    if scoped_files is None:
        pruned: dict[str, dict[str, int]] = {}
        for rel_file, fp_map in baseline.items():
            obs_map = observed_counts.get(rel_file, {})
            for fp, allowed in fp_map.items():
                obs = obs_map.get(fp, 0)
                if obs < allowed:
                    stale += allowed - obs
                kept = min(allowed, obs)
                if kept > 0:
                    pruned.setdefault(rel_file, {})[fp] = kept
        if prune and stale > 0:
            save_baseline(gate_name, pruned)
            stale = 0

    if strict_stale and stale > 0:
        new_violations.append(
            GateFinding(
                file=f"scripts/gates/baselines/{gate_name}.json",
                line=1,
                snippet=f"stale:{gate_name}:{stale}",
                message=(
                    f"{stale} stale baseline entr{'y' if stale == 1 else 'ies'} in "
                    f"{gate_name}.json — run `python scripts/gates/run_gates.py --prune`."
                ),
            )
        )

    return new_violations, baselined, stale
