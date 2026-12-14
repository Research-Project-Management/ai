"""Per-subsystem & repo-wide verification runner for `ai/`.

Usage:
    python scripts/verify.py list
    python scripts/verify.py quick
    python scripts/verify.py ci
    python scripts/verify.py subsystem <name> [--fast] [--test-only] [--no-test]
    python scripts/verify.py test <name|all> [extra pytest args...]

Subsystems:
    editor | library | project | rag | web-search | orchestrator | api | shared | evals
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SubsystemSpec:
    name: str
    src_paths: tuple[str, ...]
    test_paths: tuple[str, ...]


SUBSYSTEMS: dict[str, SubsystemSpec] = {
    "editor": SubsystemSpec(
        name="editor",
        src_paths=("src/ai/agents/editor",),
        test_paths=(
            "tests/unit/agents/editor",
            "tests/integration/test_editor_agent.py",
            "tests/integration/test_tabular_synthesis.py",
        ),
    ),
    "library": SubsystemSpec(
        name="library",
        src_paths=("src/ai/agents/library",),
        test_paths=(
            "tests/unit/agents/library",
            "tests/integration/test_library_agent.py",
        ),
    ),
    "project": SubsystemSpec(
        name="project",
        src_paths=("src/ai/agents/project",),
        test_paths=(
            "tests/unit/agents/project",
            "tests/integration/test_project_agent.py",
        ),
    ),
    "experiment": SubsystemSpec(
        name="experiment",
        src_paths=("src/ai/agents/experiment",),
        test_paths=(
            "tests/unit/agents/experiment",
            "tests/integration/test_experiment_agent.py",
        ),
    ),
    "rag": SubsystemSpec(
        name="rag",
        src_paths=("src/ai/agents/rag",),
        test_paths=(
            "tests/unit/agents/rag",
            "tests/integration/test_rag_agent.py",
            "tests/integration/test_ingestion_jobs.py",
            "tests/integration/test_attached_sources.py",
        ),
    ),
    "web-search": SubsystemSpec(
        name="web-search",
        src_paths=("src/ai/agents/web_search",),
        test_paths=(
            "tests/unit/agents/web_search",
            "tests/integration/test_web_search_agent.py",
        ),
    ),
    "orchestrator": SubsystemSpec(
        name="orchestrator",
        src_paths=("src/ai/orchestrator",),
        test_paths=(
            "tests/unit/orchestrator",
            "tests/integration/test_orchestrator.py",
            "tests/integration/test_citations.py",
        ),
    ),
    "harness": SubsystemSpec(
        name="harness",
        src_paths=("src/ai/harness",),
        test_paths=(
            "tests/unit/harness",
            "tests/integration/test_harness_ablation.py",
            "tests/integration/test_post_completion_resonance.py",
        ),
    ),
    "api": SubsystemSpec(
        name="api",
        src_paths=(
            "src/ai/api",
            "src/ai/composition",
            "src/ai/main.py",
            "src/ai/serve.py",
            "src/ai/worker.py",
        ),
        test_paths=(
            "tests/unit/api",
            "tests/integration/test_serve.py",
            "tests/integration/test_rate_limit_and_health.py",
        ),
    ),
    "shared": SubsystemSpec(
        name="shared",
        src_paths=("src/ai/shared",),
        test_paths=(
            "tests/unit/shared",
            "tests/integration/test_shared_toolkit.py",
            "tests/integration/test_config.py",
            "tests/integration/test_checkpointer.py",
            "tests/integration/test_persistence_foundation.py",
            "tests/integration/test_model_catalog.py",
            "tests/integration/test_observability.py",
            "tests/integration/test_resilience_shield.py",
            "tests/integration/test_skeleton.py",
        ),
    ),
    "evals": SubsystemSpec(
        name="evals",
        src_paths=("evals",),
        test_paths=(),
    ),
}

ALIASES: dict[str, str] = {
    "web_search": "web-search",
    "websearch": "web-search",
    "orch": "orchestrator",
}


def _venv_bin(tool: str) -> str:
    win = REPO_ROOT / ".venv" / "Scripts" / f"{tool}.exe"
    if win.exists():
        return str(win)
    posix = REPO_ROOT / ".venv" / "bin" / tool
    if posix.exists():
        return str(posix)
    return tool


def _existing(paths: tuple[str, ...]) -> list[str]:
    return [p for p in paths if (REPO_ROOT / p).exists()]


def _collect_py_files(paths: list[str]) -> list[str]:
    found: list[str] = []
    for rel in paths:
        full = REPO_ROOT / rel
        if full.is_file() and full.suffix == ".py":
            found.append(rel)
        elif full.is_dir():
            for f in sorted(full.rglob("*.py")):
                found.append(f.relative_to(REPO_ROOT).as_posix())
    return found


def _run(label: str, cmd: list[str], *, pythonpath_src: bool = False) -> int:
    env = os.environ.copy()
    if pythonpath_src:
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"src{os.pathsep}{existing_pp}" if existing_pp else "src"
    print(f"\n==> {label}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    dt = time.perf_counter() - t0
    status = "PASS" if proc.returncode == 0 else f"FAIL (exit={proc.returncode})"
    print(f"<== {label}: {status} [{dt:.2f}s]", flush=True)
    return proc.returncode


def _resolve_subsystem(raw: str) -> SubsystemSpec | None:
    key = ALIASES.get(raw.lower(), raw.lower())
    return SUBSYSTEMS.get(key)


def _cmd_list() -> int:
    print("Available subsystems:")
    for name, spec in SUBSYSTEMS.items():
        src_count = len(_collect_py_files(list(spec.src_paths)))
        test_count = len(_collect_py_files(list(spec.test_paths)))
        print(f"  - {name:<13} src={src_count:2d} files  tests={test_count:2d} files")
    print("\nCommands:")
    print("  python scripts/verify.py quick")
    print("  python scripts/verify.py ci")
    print("  python scripts/verify.py subsystem <name> [--fast] [--test-only] [--no-test]")
    print("  python scripts/verify.py test <name|all> [pytest args...]")
    return 0


def _cmd_subsystem(args: list[str]) -> int:
    if not args:
        print("Error: specify a subsystem name. Run `python scripts/verify.py list`.")
        return 2
    spec = _resolve_subsystem(args[0])
    if spec is None:
        print(f"Error: unknown subsystem '{args[0]}'. Valid: {', '.join(SUBSYSTEMS)}")
        return 2

    flags = set(args[1:])
    fast = "--fast" in flags
    test_only = "--test-only" in flags
    no_test = "--no-test" in flags

    src_targets = _existing(spec.src_paths)
    test_targets = _existing(spec.test_paths)
    py_src_files = _collect_py_files(src_targets)

    ruff = _venv_bin("ruff")
    py = _venv_bin("python")
    pyright = _venv_bin("pyright")
    pytest = _venv_bin("pytest")

    if not test_only:
        lint_targets = [*src_targets, *test_targets]
        if lint_targets and _run(f"[{spec.name}] ruff check", [ruff, "check", *lint_targets]) != 0:
            return 1
        if (
            py_src_files
            and _run(
                f"[{spec.name}] ast-gates",
                [py, "scripts/gates/run_gates.py", *py_src_files],
            )
            != 0
        ):
            return 1
        if not fast and src_targets:
            if _run(f"[{spec.name}] pyright", [pyright, *src_targets]) != 0:
                return 1

    if not no_test and test_targets:
        if _run(f"[{spec.name}] pytest", [pytest, "-q", *test_targets], pythonpath_src=True) != 0:
            return 1

    if spec.name == "orchestrator" and not no_test:
        if (
            _run(
                "[orchestrator] L5 classification gate",
                [py, "scripts/evaluate_l5_classification.py"],
                pythonpath_src=True,
            )
            != 0
        ):
            return 1
        if (
            _run(
                "[orchestrator] public OOS gate",
                [py, "scripts/evaluate_public_oos.py"],
                pythonpath_src=True,
            )
            != 0
        ):
            return 1
        if (
            _run(
                "[orchestrator] classification release gate",
                [py, "scripts/check_classification_release.py"],
                pythonpath_src=True,
            )
            != 0
        ):
            return 1

    return 0


def _cmd_test(args: list[str]) -> int:
    if not args:
        print("Error: specify a subsystem name or 'all'.")
        return 2
    pytest = _venv_bin("pytest")
    extra = args[1:]
    if args[0].lower() == "all":
        return _run("[all] pytest", [pytest, "-q", *extra], pythonpath_src=True)
    spec = _resolve_subsystem(args[0])
    if spec is None:
        print(f"Error: unknown subsystem '{args[0]}'. Valid: all, {', '.join(SUBSYSTEMS)}")
        return 2
    test_targets = _existing(spec.test_paths)
    return _run(f"[{spec.name}] pytest", [pytest, "-q", *test_targets, *extra], pythonpath_src=True)


def _cmd_quick() -> int:
    ruff = _venv_bin("ruff")
    py = _venv_bin("python")
    if _run("[quick] ruff check", [ruff, "check", "src", "tests", "scripts", "evals"]) != 0:
        return 1
    if (
        _run(
            "[quick] ast-gates (--strict-stale)",
            [py, "scripts/gates/run_gates.py", "--strict-stale"],
        )
        != 0
    ):
        return 1
    return 0


def _cmd_ci() -> int:
    if _cmd_quick() != 0:
        return 1
    vulture = _venv_bin("vulture")
    pyright = _venv_bin("pyright")
    pytest = _venv_bin("pytest")
    if _run("[ci] vulture", [vulture, "src", "--min-confidence", "80"]) != 0:
        return 1
    if _run("[ci] pyright src", [pyright, "src"]) != 0:
        return 1
    if _run("[ci] pytest", [pytest, "-q"], pythonpath_src=True) != 0:
        return 1
    if (
        _run(
            "[ci] classification release gate",
            [_venv_bin("python"), "scripts/check_classification_release.py"],
            pythonpath_src=True,
        )
        != 0
    ):
        return 1
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "list"):
        return _cmd_list()
    cmd = argv[0].lower()
    if cmd == "quick":
        return _cmd_quick()
    if cmd == "ci":
        return _cmd_ci()
    if cmd == "subsystem":
        return _cmd_subsystem(argv[1:])
    if cmd == "test":
        return _cmd_test(argv[1:])
    # Shorthand: `python scripts/verify.py library [--fast]`
    if _resolve_subsystem(cmd) is not None:
        return _cmd_subsystem(argv)
    print(f"Unknown command '{cmd}'. Run `python scripts/verify.py list`.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
