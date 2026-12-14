"""Create a reproducibility manifest for an orchestrator evaluation run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_hashes(root: Path, patterns: tuple[str, ...]) -> dict[str, str]:
    files: dict[str, str] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file() and not path.name.startswith("orchestrator_repro_manifest_"):
                files[str(path.relative_to(root)).replace("\\", "/")] = _sha256(path)
    return files


def build_manifest(
    root: Path, *, model_provider: str, model_id: str, seed: int | None
) -> dict[str, Any]:
    packages = {}
    for package in ("fastapi", "langgraph", "pydantic", "qdrant-client", "redis"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "manifest_version": "1",
        "git_head": _git("rev-parse", "HEAD"),
        "working_tree_clean": not bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "model": {"provider": model_provider, "id": model_id},
        "seed": seed,
        "packages": packages,
        "prompt_registry": [
            {"prompt_id": item.prompt_id, "version": item.version}
            for item in DEFAULT_PROMPT_REGISTRY.list()
        ],
        "artifacts": _file_hashes(
            root,
            (
                "evals/*.json",
                "evals/research/*.json",
                "evals/*.jsonl",
                "research/*.md",
                ".github/workflows/deploy.yml",
                "Dockerfile",
                "pyproject.toml",
                "uv.lock",
            ),
        ),
        "limitations": [
            "A dirty working tree is not a frozen paper release.",
            "The manifest records identifiers and hashes; it does not contain private user data.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a paper reproducibility manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-provider", default="unspecified")
    parser.add_argument("--model-id", default="unspecified")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = build_manifest(
        root,
        model_provider=args.model_provider,
        model_id=args.model_id,
        seed=args.seed,
    )
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
