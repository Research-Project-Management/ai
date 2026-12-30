"""Hygiene guard: keep shared test helpers in `tests/support/` instead of copy-pasting them."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_TESTS_ROOT = Path(__file__).resolve().parents[2]
# Helpers that must live in `tests/support/` (name -> canonical module).
_CENTRALIZED_HELPERS = {
    "_parse_sse": "tests.support.sse.parse_sse",
    "parse_sse": "tests.support.sse.parse_sse",
}


def _test_modules() -> list[Path]:
    return sorted(p for p in _TESTS_ROOT.rglob("test_*.py") if p.name != Path(__file__).name)


@pytest.mark.parametrize(
    "path", _test_modules(), ids=lambda p: p.relative_to(_TESTS_ROOT).as_posix()
)
def test_module_does_not_redefine_centralized_helpers(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    redefined = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in _CENTRALIZED_HELPERS
    ]
    assert not redefined, (
        f"{path.name} redefines {redefined}; import from tests.support instead "
        f"({', '.join(sorted(set(_CENTRALIZED_HELPERS.values())))})"
    )


@pytest.mark.parametrize(
    "path", _test_modules(), ids=lambda p: p.relative_to(_TESTS_ROOT).as_posix()
)
def test_module_builds_settings_through_the_shared_builder(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_test_settings"
    ]
    assert not offenders, (
        f"{path.name}: do not define local _test_settings; use "
        "tests.support.settings.build_settings or a named scenario builder"
    )
