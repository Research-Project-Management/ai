"""Shared pytest fixtures: keep the suite hermetic from a developer's local `.env`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from ai.shared.config.base import EnvConfigBase


def _all_settings_classes(root: type[EnvConfigBase]) -> Iterator[type[EnvConfigBase]]:
    yield root
    for sub in root.__subclasses__():
        yield from _all_settings_classes(sub)


@pytest.fixture(autouse=True)
def _ignore_local_dotenv(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings must come from explicit test input, never from `ai/.env`."""
    if request.node.get_closest_marker("real_dotenv") is not None:
        return
    for cls in _all_settings_classes(EnvConfigBase):
        monkeypatch.setitem(cls.model_config, "env_file", None)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "real_dotenv: keep the real `.env` wiring (tests the loader itself)"
    )
    config.addinivalue_line("markers", "smoke: fast checks for critical runtime invariants")
    config.addinivalue_line(
        "markers", "core: fast unit tests for agents, api, orchestrator, and shared"
    )
    config.addinivalue_line(
        "markers", "harness: architecture, guardrail, and harness matrix checks"
    )
    config.addinivalue_line(
        "markers", "evals: offline eval runner, benchmark, and dataset helper tests"
    )
    config.addinivalue_line("markers", "extended: slower full-stack integration tests")


_SMOKE_PATHS = frozenset(
    {
        "tests/unit/api/test_multi_user_concurrency.py",
        "tests/unit/harness/test_budget.py",
        "tests/unit/harness/test_security_boundaries.py",
        "tests/unit/orchestrator/test_input_classification.py",
        "tests/unit/orchestrator/test_routing_and_streaming_invariants.py",
        "tests/unit/shared/test_lease.py",
        "tests/unit/shared/test_llm_upstream_errors.py",
        "tests/unit/shared/test_redis_concurrency_gate.py",
        "tests/unit/shared/test_redis_token_budget_pipeline.py",
        "tests/unit/shared/test_stream_hub.py",
        "tests/unit/shared/test_token_budget_reservations.py",
    }
)

_EVAL_PATHS = frozenset(
    {
        "tests/unit/test_run_ai_service_dataset.py",
        "tests/unit/test_run_rag_grounded_dataset.py",
    }
)

_HARNESS_INTEGRATION_PATHS = frozenset(
    {
        "tests/integration/test_architecture_harness_matrix.py",
        "tests/integration/test_corpus_rag_harness_matrix.py",
        "tests/integration/test_harness_ablation.py",
        "tests/integration/test_post_completion_resonance.py",
        "tests/integration/test_routing_harness_matrix.py",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign risk-based CI tiers without duplicating tests or moving files."""
    for item in items:
        path = Path(item.path).relative_to(Path.cwd()).as_posix()
        if path in _SMOKE_PATHS:
            item.add_marker(pytest.mark.smoke)
        if path.startswith("tests/unit/evals/") or path in _EVAL_PATHS:
            item.add_marker(pytest.mark.evals)
        elif path.startswith("tests/unit/harness/") or path in _HARNESS_INTEGRATION_PATHS:
            item.add_marker(pytest.mark.harness)
        elif path.startswith("tests/unit/"):
            item.add_marker(pytest.mark.core)
        elif path.startswith("tests/integration/"):
            item.add_marker(pytest.mark.extended)
