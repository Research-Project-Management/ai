"""Shared pytest fixtures: keep the suite hermetic from a developer's local `.env`."""

from __future__ import annotations

from collections.abc import Iterator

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
