"""Unit tests for L4a extensions: slash commands and 2-phase skills."""

from __future__ import annotations

from ai.shared.extensions.commands import CommandRegistry, parse_slash_command
from ai.shared.extensions.skills import SkillRegistry, create_load_skill_tool


def test_command_registry_parses_and_dispatches_outside_llm_history() -> None:
    reg = CommandRegistry()
    assert parse_slash_command("normal question") is None
    assert reg.dispatch("normal question") is None
    assert reg.dispatch("/unknown_cmd") is None
    assert reg.dispatch("/plan") is None

    # /compact
    compact = reg.dispatch("/compact")
    assert compact is not None and compact.force_compact is True

    # /remember
    rem = reg.dispatch("/remember citation_style = IEEE")
    assert rem is not None and rem.handled is True
    assert rem.remember_kv == ("citation_style", "IEEE")

    bad_rem = reg.dispatch("/remember missing_equals")
    assert bad_rem is not None and bad_rem.handled is True and bad_rem.remember_kv is None

    # /review steers without preset injection
    rev = reg.dispatch("/review check methodology")
    assert rev is not None and rev.handled is False
    assert rev.context_patch is None
    assert rev.steer_text and "check methodology" in rev.steer_text


def test_skill_registry_digest_dedup_and_lazy_load_tool() -> None:
    reg = SkillRegistry()
    assert len(reg.list_summaries()) >= 3

    # First call renders compact catalog; second call with same digest returns empty string (O(1))
    catalog, digest = reg.render_catalog_if_changed(None)
    assert "<available_skills>" in catalog
    assert "literature-matrix" in catalog
    again, digest2 = reg.render_catalog_if_changed(digest)
    assert again == ""
    assert digest2 == digest

    # Lazy tool loads full instructions on demand
    tool = create_load_skill_tool(reg)
    content = tool.invoke({"name": "literature-matrix"})
    assert '<skill_content name="literature-matrix">' in content
    missing = tool.invoke({"name": "does-not-exist"})
    assert "not available" in missing
