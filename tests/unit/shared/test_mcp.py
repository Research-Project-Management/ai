"""Unit tests for per-workspace Streamable HTTP MCP client, atomic swap, and secret scrubbing."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from ai.shared.extensions.mcp import (
    McpServerConfig,
    McpWorkspaceRegistry,
    build_mcp_langchain_tools,
    normalize_mcp_tool_name,
    scrub_mcp_secrets,
)


def test_mcp_tool_name_normalization_pins_slug_and_bounds_length() -> None:
    clean = normalize_mcp_tool_name("zotero", "search_items")
    assert clean == "mcp__zotero__search_items"

    lossy = normalize_mcp_tool_name("zotero", "search/items@v2")
    assert lossy.startswith("mcp__zotero__search_items_v2_")
    assert len(lossy) <= 64

    long_name = normalize_mcp_tool_name("github", "very_long_tool_name_" * 5)
    assert long_name.startswith("mcp__github__")
    assert len(long_name) <= 64
    assert long_name == normalize_mcp_tool_name("github", "very_long_tool_name_" * 5)


def test_mcp_secret_scrubbing_and_config_validation() -> None:
    scrubbed = scrub_mcp_secrets(
        "Failed calling API with Bearer tok_abc123 and my_secret_42",
        secret_values=("my_secret_42",),
    )
    assert "tok_abc123" not in scrubbed
    assert "my_secret_42" not in scrubbed
    assert scrubbed.count("[redacted]") == 2

    with pytest.raises(ValidationError):
        McpServerConfig(slug="BAD SLUG!", url="https://example.com")
    with pytest.raises(ValidationError):
        McpServerConfig(slug="ok", url="ftp://example.com")


@pytest.mark.asyncio
async def test_mcp_registry_atomic_swap_on_demand_and_tenant_isolation() -> None:
    class _GoodTransport:
        def __init__(self, tools: list[dict[str, Any]]) -> None:
            self._tools = tools
            self.called: list[tuple[str, dict[str, Any]]] = []

        async def list_tools(self) -> list[dict[str, Any]]:
            return self._tools

        async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any:
            self.called.append((raw_name, arguments))
            return f"ok:{raw_name}:super_secret_key"

    class _FailingTransport:
        async def list_tools(self) -> list[dict[str, Any]]:
            raise RuntimeError("network down")

        async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any:
            del raw_name, arguments
            return ""

    reg = McpWorkspaceRegistry()
    reg.upsert("space-a", McpServerConfig(slug="zotero", url="https://mcp.example.com/z"))
    assert len(reg.list_servers("space-a")) == 1
    assert reg.list_servers("space-b") == []

    t1 = _GoodTransport([{"name": "find_item", "description": "Find Zotero item"}])
    descs = await reg.refresh("space-a", "zotero", t1)
    assert len(descs) == 1
    assert descs[0].pinned_name == "mcp__zotero__find_item"

    # Atomic rollback: failed refresh keeps previous tool generation intact
    with pytest.raises(RuntimeError, match="network down"):
        await reg.refresh("space-a", "zotero", _FailingTransport())
    assert len(reg.list_tools("space-a", "zotero")) == 1

    # Eager adapter calls raw wire name and scrubs secrets
    eager_tools = build_mcp_langchain_tools(descs, t1, secret_values=("super_secret_key",))
    res = await eager_tools[0].ainvoke({"arguments": {"q": "llm"}})
    assert t1.called == [("find_item", {"q": "llm"})]
    assert "super_secret_key" not in res
    assert "[redacted]" in res

    # On-demand proxy exposes load_tools + call_tool proxies
    lazy_tools = build_mcp_langchain_tools(
        descs,
        t1,
        tool_loading="on_demand",
        server_slug="zotero",
        secret_values=("super_secret_key",),
    )
    assert len(lazy_tools) == 2
    assert lazy_tools[0].name == "mcp__zotero__load_tools"
    assert lazy_tools[1].name == "mcp__zotero__call_tool"
    lazy_call_res = await lazy_tools[1].ainvoke(
        {"tool_name": "mcp__zotero__find_item", "arguments": {"q": "rag"}}
    )
    assert "super_secret_key" not in lazy_call_res
    assert "[redacted]" in lazy_call_res
    catalog = await lazy_tools[0].ainvoke({})
    assert "mcp__zotero__find_item" in catalog
