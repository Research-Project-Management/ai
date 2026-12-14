"""Invariants for the canonical domain-agent package boundary."""

from __future__ import annotations

import importlib
from pathlib import Path

AGENTS_ROOT = Path(__file__).resolve().parents[3] / "src" / "ai" / "agents"
AGENT_NAMES = ("editor", "experiment", "library", "project", "rag", "web_search")


def test_every_agent_has_the_canonical_entrypoint_surface() -> None:
    for agent_name in AGENT_NAMES:
        agent_root = AGENTS_ROOT / agent_name
        assert (agent_root / "manifest.py").is_file()
        assert (agent_root / "entrypoint.py").is_file()
        assert (agent_root / "module.py").is_file()
        assert (agent_root / "workflow").is_dir()


def test_every_agent_manifest_exposes_stable_identity_metadata() -> None:
    for agent_name in AGENT_NAMES:
        manifest = importlib.import_module(f"ai.agents.{agent_name}.manifest")
        assert isinstance(manifest.AGENT_NAME, str)
        assert manifest.AGENT_NAME.endswith("_agent")
        assert isinstance(manifest.AGENT_DESCRIPTION, str)
        assert manifest.AGENT_DESCRIPTION.strip()
        assert isinstance(manifest.AGENT_CAPABILITIES, tuple)
        assert manifest.AGENT_CAPABILITIES


def test_capabilities_and_adapters_use_the_canonical_namespaces() -> None:
    legacy_roots = (
        "editor/context",
        "editor/gateway",
        "editor/github",
        "editor/patching",
        "editor/tabular",
        "editor/tools",
        "experiment/application",
        "library/analytics",
        "library/gateway",
        "library/tools",
        "project/analytics",
        "project/gateway",
        "project/resolution",
        "project/tools",
        "rag/ingestion",
        "rag/retrieval",
        "web_search/fetch",
        "web_search/ranking",
        "web_search/search",
    )
    for legacy_root in legacy_roots:
        assert not (AGENTS_ROOT / legacy_root).exists()
