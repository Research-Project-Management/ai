"""Unit tests locking the Multi-Agent dataset benchmark suite (`evals.datasets`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evals.datasets.runner import (
    format_experiment_markdown,
    main,
    run_dataset_experiment,
    serialize_reports_json,
)


@pytest.mark.asyncio
async def test_dataset_experiment_compares_topologies_under_bare_profile() -> None:
    """`hub_spoke_l4` outperforms `single_flat` and `sequential_chain` under `harness_profile=bare`."""
    reports = await run_dataset_experiment(
        dataset="all",
        harness_profile="bare",
        live=False,
        trials=3,
        k=3,
        seed=42,
    )
    assert len(reports) == 6
    by_key = {(r.dataset, r.architecture): r for r in reports}

    sapi_flat = by_key[("stateful_api", "single_flat")]
    sapi_seq = by_key[("stateful_api", "sequential_chain")]
    sapi_l4 = by_key[("stateful_api", "hub_spoke_l4")]
    assert sapi_l4.summary.pass_hat_k == 1.0
    assert sapi_l4.collateral_damage_rate == 0.0
    assert sapi_l4.clarification_accuracy == 1.0
    assert sapi_flat.summary.pass_hat_k < sapi_l4.summary.pass_hat_k
    assert sapi_flat.collateral_damage_rate > 0.0
    assert "FM-2.2" in sapi_flat.summary.mast_counts
    assert sapi_seq.summary.pass_hat_k < sapi_l4.summary.pass_hat_k
    assert "FM-3.1" in sapi_seq.summary.mast_counts

    sci_flat = by_key[("scientific_qa", "single_flat")]
    sci_seq = by_key[("scientific_qa", "sequential_chain")]
    sci_l4 = by_key[("scientific_qa", "hub_spoke_l4")]
    assert sci_l4.summary.pass_hat_k == 1.0
    assert sci_l4.selective_precision == 1.0
    assert sci_flat.summary.pass_hat_k < sci_l4.summary.pass_hat_k
    assert sci_seq.summary.pass_hat_k < sci_l4.summary.pass_hat_k

    md = format_experiment_markdown(reports, mode_label="offline-test")
    assert "## Cost-Accuracy Pareto Frontier" in md
    parsed_json = json.loads(serialize_reports_json(reports))
    assert len(parsed_json) == 6


def test_dataset_cli_main_writes_json_report(tmp_path: Path) -> None:
    """CLI entrypoint writes structured JSON report and exits 0 when `hub_spoke_l4` passes."""
    out_json = tmp_path / "exp_report.json"
    exit_code = main(
        [
            "--dataset",
            "stateful_api",
            "--architecture",
            "hub_spoke_l4",
            "--offline",
            "--trials",
            "2",
            "-k",
            "2",
            "--limit",
            "2",
            "--report-out",
            str(out_json),
        ]
    )
    assert exit_code == 0
    assert out_json.is_file()
