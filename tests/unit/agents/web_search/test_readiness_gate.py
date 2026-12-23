import json

from evals.web_search.readiness import check_benchmark


def test_readiness_gate_fails_closed_for_draft_manifest() -> None:
    result = check_benchmark(__import__("pathlib").Path("evals/web_search/benchmark_manifest.json"))

    assert result.passed is False
    assert "dataset_not_reviewed" in result.reasons
    assert "slo_missing" not in result.reasons


def test_readiness_gate_accepts_reviewed_manifest(tmp_path) -> None:
    cases = [
        {"id": f"case-{index}", "slice": slice_name}
        for index, slice_name in enumerate(
            ["factual", "scholarly", "multi_source", "no_answer", "conflict", "security"] * 5
        )
    ]
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "status": "reviewed",
                "cases": cases,
                "slo": {
                    "max_error_rate": 0.01,
                    "max_p95_latency_ms": 5000,
                    "max_cost_usd": 0.1,
                },
                "load_evidence": {"latency_samples": 100},
            }
        ),
        encoding="utf-8",
    )

    assert check_benchmark(path).passed is True
