"""Clean-as-You-Code PR diff coverage gate for `ai/`.

Reads a Cobertura `coverage.xml` produced by `pytest --cov=src/ai --cov-report=xml`
and enforces a minimum line coverage threshold on lines added/modified vs `--base`.

Usage:
    python scripts/gates/verify_diff_coverage.py --base=origin/master --min=80
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from defusedxml import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[2]
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _changed_lines(base_ref: str) -> dict[str, set[int]]:
    res = subprocess.run(
        ["git", "diff", "--unified=0", f"{base_ref}...HEAD", "--", "src/ai"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        # Fallback to working tree diff when base_ref is not available locally
        res = subprocess.run(
            ["git", "diff", "--unified=0", "HEAD", "--", "src/ai"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    for line in res.stdout.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
        elif current_file and line.startswith("@@ "):
            m = HUNK_RE.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2) or "1")
                if count > 0:
                    changed.setdefault(current_file, set()).update(range(start, start + count))
    return changed


def _load_coverage_xml(xml_path: Path) -> dict[str, dict[int, int]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    cov: dict[str, dict[int, int]] = {}
    for cls in root.findall(".//class"):
        filename = cls.attrib.get("filename", "").replace("\\", "/")
        if not filename.startswith("src/ai/"):
            filename = f"src/ai/{filename.lstrip('./')}"
        line_map = cov.setdefault(filename, {})
        for ln in cls.findall("./lines/line"):
            num = int(ln.attrib["number"])
            hits = int(ln.attrib["hits"])
            line_map[num] = max(line_map.get(num, 0), hits)
    return cov


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="origin/master")
    parser.add_argument("--min", type=float, default=80.0)
    parser.add_argument("--xml", default="coverage.xml")
    args = parser.parse_args()

    changed = _changed_lines(args.base)
    if not changed:
        print("[PASS] diff-coverage: no changed lines in src/ai/.")
        return 0

    xml_path = REPO_ROOT / args.xml
    if not xml_path.exists():
        print(f"[FAIL] diff-coverage: missing {args.xml}. Run pytest --cov=src/ai --cov-report=xml.")
        return 1

    cov = _load_coverage_xml(xml_path)
    total = 0
    covered = 0
    uncovered_samples: list[str] = []

    for rel_file, line_nums in sorted(changed.items()):
        file_cov = cov.get(rel_file, {})
        for ln in sorted(line_nums):
            if ln in file_cov:
                total += 1
                if file_cov[ln] > 0:
                    covered += 1
                elif len(uncovered_samples) < 25:
                    uncovered_samples.append(f"{rel_file}:{ln}")

    if total == 0:
        print("[PASS] diff-coverage: 0 executable changed lines in src/ai/.")
        return 0

    pct = (covered / total) * 100.0
    if pct < args.min:
        print(f"[FAIL] diff-coverage: {pct:.1f}% ({covered}/{total}) < {args.min:.1f}%")
        for s in uncovered_samples:
            print(f"  - uncovered: {s}")
        return 1

    print(f"[PASS] diff-coverage: {pct:.1f}% ({covered}/{total}) >= {args.min:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
