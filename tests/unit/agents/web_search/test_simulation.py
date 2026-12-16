from evals.web_search.simulate import run_simulation


def test_simulation_covers_all_web_search_slices() -> None:
    report = run_simulation()

    assert report["summary"] == {
        "total": 36,
        "passed": 36,
        "pass_rate": 1.0,
        "slices": ["factual", "scholarly", "multi_source", "no_answer", "conflict", "security"],
    }
