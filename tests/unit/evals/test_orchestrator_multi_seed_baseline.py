from evals.orchestrator.multi_seed_baseline import aggregate_seed_reports


def test_aggregate_seed_reports_keeps_seed_uncertainty_separate() -> None:
    payload = aggregate_seed_reports(
        [
            {
                "seed": 1,
                "reports": [
                    {"dataset": "d", "architecture": "a", "pass_at_1": 0.5, "pass_hat_k": 0.4}
                ],
            },
            {
                "seed": 2,
                "reports": [
                    {"dataset": "d", "architecture": "a", "pass_at_1": 1.0, "pass_hat_k": 0.8}
                ],
            },
        ]
    )
    assert payload[0]["seed_count"] == 2
    assert payload[0]["mean_pass_at_1"] == 0.75
    assert payload[0]["mean_pass_hat_k"] == 0.6
    assert payload[0]["mean_pass_at_1_ci95"][0] < 0.75 < payload[0]["mean_pass_at_1_ci95"][1]
