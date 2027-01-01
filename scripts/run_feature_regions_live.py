"""Run feature-region cases against an in-process HTTP server on an ephemeral port."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

REGIONS = ROOT / "evals" / "datasets" / "feature_regions"


def load_dataset_runner() -> Any:
    """Load the dataset runner after making direct script execution import-safe."""
    from scripts.run_ai_service_dataset import main_async

    return main_async


def load_local_app() -> Any:
    """Load the app with isolated in-memory dependencies for this experiment."""
    os.environ["QDRANT_URL"] = ""
    os.environ["REDIS_URL"] = ""
    os.environ["REDIS_CACHE_URL"] = ""
    from ai.main import app

    return app


async def wait_until_started(server: uvicorn.Server, timeout_seconds: float) -> int:
    deadline = time.monotonic() + timeout_seconds
    while not server.started and not server.should_exit:
        if time.monotonic() >= deadline:
            raise TimeoutError("local ai-service did not start within the startup budget")
        await asyncio.sleep(0.25)
    if not server.servers or not server.servers[0].sockets:
        raise RuntimeError("uvicorn did not expose an HTTP socket")
    return int(server.servers[0].sockets[0].getsockname()[1])


def load_region_cases(limit_per_region: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(REGIONS.glob("*.jsonl")):
        if limit_per_region is None:
            selected = path.read_text(encoding="utf-8").splitlines()
        else:
            selected = path.read_text(encoding="utf-8").splitlines()[:limit_per_region]
        rows.extend(json.loads(line) for line in selected if line.strip())
    return rows


async def main_async(args: argparse.Namespace) -> int:
    run_dataset = load_dataset_runner()
    config = uvicorn.Config(load_local_app(), host="127.0.0.1", port=0, workers=1, log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())
    try:
        port = await wait_until_started(server, args.startup_timeout_seconds)
        cases = load_region_cases(args.limit_per_region)
        if args.max_cases is not None:
            cases = cases[: args.max_cases]
        temp_dataset = ROOT / "evals" / "reports" / "feature_regions_live_cases.jsonl"
        temp_dataset.parent.mkdir(parents=True, exist_ok=True)
        temp_dataset.write_text(
            "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
            encoding="utf-8",
        )
        runner_args = Namespace(
            dataset=str(temp_dataset),
            url=f"http://127.0.0.1:{port}",
            env=str(ROOT / ".env"),
            output=args.output,
            limit=None,
            timeout_seconds=args.timeout_seconds,
        )
        return await run_dataset(runner_args)
    finally:
        server.should_exit = True
        await server_task


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-per-region", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--output", default=".evals-runtime/feature_regions_live.json")
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument("--startup-timeout-seconds", type=float, default=240.0)
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
