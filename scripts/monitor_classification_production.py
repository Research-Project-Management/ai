"""Collect and compare privacy-safe production classification windows."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from ai.shared.resilience.metrics import compare_classification_drift


def _now() -> datetime:
    return datetime.now(UTC)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"line {line_number}: snapshot must be an object")
        rows.append(value)
    return rows


def _quality_from_response(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("classification_metrics", payload)
    if not isinstance(metrics, dict):
        raise ValueError("health response has no classification_metrics object")
    quality = metrics.get("quality", metrics)
    if not isinstance(quality, dict) or not isinstance(quality.get("distributions"), dict):
        raise ValueError("health response has no classification quality distributions")
    return quality


def collect_snapshot(url: str, *, worker_id: str, internal_key: str | None) -> dict[str, Any]:
    try:
        headers = {"X-Internal-Key": internal_key} if internal_key else None
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url.rstrip("/") + "/health/resilience", headers=headers)
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(f"worker {worker_id} health request failed: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"worker {worker_id} health response must be an object")
    return {
        "observed_at": _now().isoformat(),
        "worker_id": worker_id,
        "quality": _quality_from_response(payload),
    }


def append_snapshots(path: Path, snapshots: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for snapshot in snapshots:
            handle.write(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n")


def aggregate_window(rows: list[dict[str, Any]], *, window_id: str) -> dict[str, Any]:
    latest_by_worker: dict[str, dict[str, Any]] = {}
    for row in rows:
        worker_id = str(row.get("worker_id", "unknown"))
        previous = latest_by_worker.get(worker_id)
        if previous is None or str(row.get("observed_at", "")) > str(
            previous.get("observed_at", "")
        ):
            latest_by_worker[worker_id] = row
    sample_count = 0
    confidence_sum = 0.0
    context_fact_sum = 0.0
    distributions: dict[str, dict[str, int]] = {}
    for row in latest_by_worker.values():
        quality = row.get("quality")
        if not isinstance(quality, dict):
            raise ValueError("snapshot is missing quality")
        count = int(quality.get("sample_count", 0))
        if count < 0:
            raise ValueError("sample_count cannot be negative")
        sample_count += count
        confidence_sum += float(quality.get("mean_confidence", 0.0)) * count
        context_fact_sum += float(quality.get("mean_context_fact_count", 0.0)) * count
        raw_distributions = quality.get("distributions", {})
        if not isinstance(raw_distributions, dict):
            raise ValueError("quality distributions must be an object")
        for dimension, values in raw_distributions.items():
            if not isinstance(values, dict):
                raise ValueError(f"distribution {dimension} must be an object")
            target = distributions.setdefault(str(dimension), {})
            for label, value in values.items():
                target[str(label)] = target.get(str(label), 0) + int(value)
    return {
        "window_id": window_id,
        "created_at": _now().isoformat(),
        "sample_count": sample_count,
        "mean_confidence": round(confidence_sum / sample_count, 6) if sample_count else 0.0,
        "mean_context_fact_count": round(context_fact_sum / sample_count, 6)
        if sample_count
        else 0.0,
        "distributions": distributions,
    }


def _window_distributions(window: dict[str, Any]) -> dict[str, dict[str, int | float]]:
    distributions = window.get("distributions")
    if not isinstance(distributions, dict):
        raise ValueError("window has no distributions")
    return {
        str(dimension): {str(label): float(value) for label, value in values.items()}
        for dimension, values in distributions.items()
        if isinstance(values, dict)
    }


def compare_windows(
    baseline: dict[str, Any], current: dict[str, Any], threshold: float
) -> dict[str, Any]:
    report = compare_classification_drift(
        _window_distributions(baseline),
        _window_distributions(current),
        threshold=threshold,
    )
    return {
        **report,
        "baseline_window": baseline.get("window_id"),
        "current_window": current.get("window_id"),
        "baseline_samples": baseline.get("sample_count", 0),
        "current_samples": current.get("sample_count", 0),
        "action": "review" if report["drift_detected"] else "observe",
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _collect_command(args: argparse.Namespace) -> int:
    key = args.internal_key or os.environ.get("FLUX_INTERNAL_KEY")
    snapshots = [
        collect_snapshot(url, worker_id=str(index), internal_key=key)
        for index, url in enumerate(args.worker, 1)
    ]
    append_snapshots(args.output, snapshots)
    print(f"collected worker snapshots: {len(snapshots)}")
    return 0


def _aggregate_command(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.input)
    if args.since_hours is not None:
        cutoff = _now() - timedelta(hours=args.since_hours)
        rows = [row for row in rows if datetime.fromisoformat(row["observed_at"]) >= cutoff]
    if not rows:
        raise ValueError("no snapshots available for the requested window")
    window = aggregate_window(rows, window_id=args.window_id)
    _write_json(args.output, window)
    print(f"window samples: {window['sample_count']}")
    return 0


def _monitor_command(args: argparse.Namespace) -> int:
    args.output = args.snapshot_log
    while True:
        _collect_command(args)
        if args.baseline.exists():
            current = aggregate_window(
                _read_jsonl(args.snapshot_log), window_id=args.current_window
            )
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            report = compare_windows(baseline, current, args.drift_threshold)
            print(json.dumps(report, ensure_ascii=False, sort_keys=True))
            if report["drift_detected"]:
                print("classification drift detected; manual review required")
        if args.interval_seconds <= 0:
            return 0
        time.sleep(args.interval_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--worker", action="append", required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--internal-key")
    collect.set_defaults(handler=_collect_command)

    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--input", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--window-id", required=True)
    aggregate.add_argument("--since-hours", type=float)
    aggregate.set_defaults(handler=_aggregate_command)

    monitor = subparsers.add_parser("monitor")
    monitor.add_argument("--worker", action="append", required=True)
    monitor.add_argument("--snapshot-log", type=Path, required=True)
    monitor.add_argument("--baseline", type=Path, required=True)
    monitor.add_argument("--current-window", default="current")
    monitor.add_argument("--drift-threshold", type=float, default=0.1)
    monitor.add_argument("--interval-seconds", type=float, default=0.0)
    monitor.add_argument("--internal-key")
    monitor.set_defaults(output=None, handler=_monitor_command)

    args = parser.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
