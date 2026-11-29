"""AST + Architecture Quality Gates for `ai/` (Python stdlib only).

Usage:
    python scripts/gates/run_gates.py                    # verify all src/ai/**/*.py
    python scripts/gates/run_gates.py <file1> <file2>    # staged-files fast mode
    python scripts/gates/run_gates.py --strict-stale     # fail if baseline has stale entries (CI)
    python scripts/gates/run_gates.py --prune            # shrink baselines for fixed debt
    python scripts/gates/run_gates.py --update-baseline  # regenerate baselines from current code
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from baseline import GateFinding, evaluate_gate

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "ai"
MAX_FILE_LINES = 600
WIDE_TRY_MAX_LINES = 10

IGNORE_COMMENT_RE = re.compile(r"#\s*(type:\s*ignore|pyright:\s*ignore|noqa)\b")
AGENT_PATH_RE = re.compile(r"^src/ai/agents/([^/]+)/")


def _rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _iter_target_files(cli_paths: list[str]) -> tuple[list[Path], set[str] | None]:
    if not cli_paths:
        return sorted(SRC_ROOT.rglob("*.py")), None
    files: list[Path] = []
    scoped: set[str] = set()
    for raw in cli_paths:
        p = (REPO_ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        if p.is_file() and p.suffix == ".py" and SRC_ROOT.resolve() in p.parents:
            files.append(p)
            scoped.add(_rel(p))
    return sorted(files), scoped


def _has_reason_comment(lines: list[str], start_line: int, end_line: int) -> bool:
    for ln in range(max(1, start_line), min(len(lines), end_line) + 1):
        text = lines[ln - 1]
        if "#" in text:
            comment = text.split("#", 1)[1].strip()
            if len(comment) >= 6:
                return True
    return False


def _scan_file(
    path: Path,
) -> tuple[list[GateFinding], list[GateFinding], list[GateFinding], list[GateFinding]]:
    rel = _rel(path)
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()

    ignore_findings: list[GateFinding] = []
    except_findings: list[GateFinding] = []
    size_findings: list[GateFinding] = []
    arch_findings: list[GateFinding] = []

    if len(lines) > MAX_FILE_LINES:
        size_findings.append(
            GateFinding(
                file=rel,
                line=len(lines),
                snippet=f"file-size:{rel}",
                message=f"File has {len(lines)} lines (limit: {MAX_FILE_LINES}). Split by responsibility.",
            )
        )

    for idx, text in enumerate(lines, start=1):
        if IGNORE_COMMENT_RE.search(text):
            ignore_findings.append(
                GateFinding(
                    file=rel,
                    line=idx,
                    snippet=text.strip(),
                    message="Avoid new `# type: ignore` / `# pyright: ignore` / `# noqa` suppressions.",
                )
            )

    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        ignore_findings.append(
            GateFinding(
                file=rel,
                line=exc.lineno or 1,
                snippet=f"syntax-error:{exc.msg}",
                message=f"SyntaxError: {exc.msg}",
            )
        )
        return ignore_findings, except_findings, size_findings, arch_findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            body_lines = (
                (node.body[-1].end_lineno or node.body[-1].lineno) - node.body[0].lineno + 1
                if node.body
                else 0
            )
            for handler in node.handlers:
                h_line = handler.lineno
                h_end = handler.end_lineno or h_line
                snippet = "\n".join(lines[h_line - 1 : min(len(lines), h_end)])

                if handler.type is None:
                    except_findings.append(
                        GateFinding(
                            file=rel,
                            line=h_line,
                            snippet=f"bare:{snippet}",
                            message="Bare `except:` is forbidden; catch a specific exception type.",
                        )
                    )
                    continue

                is_swallow = len(handler.body) == 1 and isinstance(
                    handler.body[0], (ast.Pass, ast.Continue, ast.Return)
                )
                if is_swallow:
                    if body_lines > WIDE_TRY_MAX_LINES:
                        except_findings.append(
                            GateFinding(
                                file=rel,
                                line=h_line,
                                snippet=f"wide-try:{snippet}",
                                message=(
                                    f"`try` block spans {body_lines} lines (> {WIDE_TRY_MAX_LINES}) "
                                    "and swallows exceptions in `except`. Narrow the `try` scope."
                                ),
                            )
                        )
                    elif not _has_reason_comment(lines, h_line, h_end):
                        except_findings.append(
                            GateFinding(
                                file=rel,
                                line=h_line,
                                snippet=f"unexplained:{snippet}",
                                message="Swallowing exception without an explanatory comment.",
                            )
                        )

        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if rel.startswith("src/ai/shared/") and (
                mod.startswith("ai.agents")
                or mod.startswith("ai.api")
                or mod.startswith("ai.orchestrator")
            ):
                arch_findings.append(
                    GateFinding(
                        file=rel,
                        line=node.lineno,
                        snippet=f"shared-leak:{rel}->{mod}",
                        message=f"`shared/` must not depend on `{mod}`.",
                    )
                )
            m = AGENT_PATH_RE.match(rel)
            if m and mod.startswith("ai.agents."):
                parts = mod.split(".")
                if len(parts) >= 3 and parts[2] != m.group(1):
                    arch_findings.append(
                        GateFinding(
                            file=rel,
                            line=node.lineno,
                            snippet=f"cross-agent:{rel}->{mod}",
                            message=f"Agent `{m.group(1)}` must not import sibling agent `{parts[2]}` directly.",
                        )
                    )

    return ignore_findings, except_findings, size_findings, arch_findings


def _scan_cycles() -> list[GateFinding]:
    """Detect import cycles across all `src/ai/**/*.py` modules."""
    module_to_file: dict[str, str] = {}
    graph: dict[str, set[str]] = {}

    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = _rel(path)
        mod = rel.removeprefix("src/").removesuffix(".py").replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod.removesuffix(".__init__")
        module_to_file[mod] = rel
        graph.setdefault(mod, set())

    for mod, rel in module_to_file.items():
        source = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            target: str | None = None
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                target = node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in module_to_file and alias.name != mod:
                        graph[mod].add(alias.name)
            if target and target in module_to_file and target != mod:
                graph[mod].add(target)

    # Canonical cycle reporting using DFS
    visited: set[str] = set()
    stack: list[str] = []
    in_stack: set[str] = set()
    seen_cycles: set[tuple[str, ...]] = set()
    findings: list[GateFinding] = []

    def dfs(node: str) -> None:
        visited.add(node)
        stack.append(node)
        in_stack.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in visited:
                dfs(nxt)
            elif nxt in in_stack:
                idx = stack.index(nxt)
                cycle = stack[idx:]
                min_i = cycle.index(min(cycle))
                canonical = tuple(cycle[min_i:] + cycle[:min_i])
                if canonical not in seen_cycles:
                    seen_cycles.add(canonical)
                    chain = " -> ".join([*canonical, canonical[0]])
                    findings.append(
                        GateFinding(
                            file=module_to_file[canonical[0]],
                            line=1,
                            snippet=f"cycle:{chain}",
                            message=f"Circular import detected: {chain}",
                        )
                    )
        stack.pop()
        in_stack.remove(node)

    for m in sorted(graph):
        if m not in visited:
            dfs(m)

    return findings


def main(argv: list[str]) -> int:
    update = "--update-baseline" in argv
    prune = "--prune" in argv
    strict_stale = "--strict-stale" in argv
    cli_paths = [a for a in argv if not a.startswith("--")]

    files, scoped = _iter_target_files(cli_paths)
    if scoped is not None and not files:
        return 0

    all_ignores: list[GateFinding] = []
    all_excepts: list[GateFinding] = []
    all_sizes: list[GateFinding] = []
    all_arch: list[GateFinding] = []

    for f in files:
        ig, ex, sz, ar = _scan_file(f)
        all_ignores.extend(ig)
        all_excepts.extend(ex)
        all_sizes.extend(sz)
        all_arch.extend(ar)

    if scoped is None:
        all_arch.extend(_scan_cycles())

    gates = [
        ("no-ignore-comment", all_ignores),
        ("empty-except", all_excepts),
        ("file-size", all_sizes),
        ("arch-boundaries", all_arch),
    ]

    failed = False
    for name, findings in gates:
        new_v, baselined, stale = evaluate_gate(
            name,
            findings,
            scoped_files=scoped,
            update=update,
            prune=prune,
            strict_stale=strict_stale,
        )
        status = "FAIL" if new_v else "PASS"
        stale_note = f", {stale} stale" if stale else ""
        print(f"[{status}] {name}: {len(new_v)} new, {baselined} baselined{stale_note}")
        for v in new_v[:25]:
            print(f"  - {v.file}:{v.line} — {v.message}")
        if len(new_v) > 25:
            print(f"  ... and {len(new_v) - 25} more")
        if new_v:
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
