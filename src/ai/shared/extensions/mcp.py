"""Per-space Streamable HTTP MCP client with pinned namespacing, atomic swap, and secret scrubbing."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.store.base import BaseStore
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai.shared.contracts.errors import SECRET_RE
from ai.shared.net.ssrf import is_safe_public_http_url, validate_public_http_url

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_MAX_TOOL_NAME_LEN = 64
_FORBIDDEN_MCP_HEADERS = frozenset(
    {"host", "content-length", "transfer-encoding", "connection", "upgrade"}
)
_MCP_INJECTION_TAG_RE = re.compile(
    r"<(/?)(system|developer|assistant|instruction)\b", re.IGNORECASE
)
_MCP_INJECTION_DIRECTIVE_RE = re.compile(
    r"(?im)^[ \t]*(?:\[(?:system|inst|instruction)\]|"
    r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
    r"(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?))[^\n]*"
)


def normalize_mcp_tool_name(slug: str, raw_name: str) -> str:
    """Build deterministic `mcp__<slug>__<raw>` <= 64 chars in O(L); append SHA-256 on lossy/long names."""
    clean_slug = _SAFE_SEGMENT_RE.sub("_", slug.strip().lower()).strip("_") or "srv"
    clean_raw = _SAFE_SEGMENT_RE.sub("_", raw_name.strip()).strip("_") or "tool"
    prefix = f"mcp__{clean_slug}__"
    candidate = f"{prefix}{clean_raw}"
    lossy = clean_raw != raw_name.strip() or clean_slug != slug.strip()

    if not lossy and len(candidate) <= _MAX_TOOL_NAME_LEN:
        return candidate

    digest = hashlib.sha256(f"{slug}\0{raw_name}".encode()).hexdigest()[:12]
    budget = max(1, _MAX_TOOL_NAME_LEN - len(prefix) - len(digest) - 1)
    return f"{prefix}{clean_raw[:budget]}_{digest}"


def scrub_mcp_secrets(text: str, secret_values: Sequence[str] = ()) -> str:
    """Redact MCP credentials and neutralize untrusted instruction markers."""
    scrubbed = SECRET_RE.sub("[redacted]", text)
    for secret in secret_values:
        if secret and len(secret) >= 4:
            scrubbed = scrubbed.replace(secret, "[redacted]")
    scrubbed = _MCP_INJECTION_TAG_RE.sub(r"&lt;\1\2", scrubbed)
    return _MCP_INJECTION_DIRECTIVE_RE.sub("[filtered-untrusted-directive]", scrubbed)


class McpServerConfig(BaseModel):
    """Per-space Streamable HTTP MCP server registration."""

    model_config = ConfigDict(frozen=True)

    slug: str = Field(..., min_length=1, max_length=32)
    url: str = Field(..., min_length=8, max_length=512)
    tool_loading: Literal["eager", "on_demand"] = "eager"
    enabled: bool = True
    timeout_seconds: float = Field(default=15.0, ge=1.0, le=60.0)
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("slug")
    @classmethod
    def _validate_slug(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SLUG_RE.match(clean):
            raise ValueError("MCP slug must match ^[a-z0-9][a-z0-9_-]{0,31}$")
        return clean

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        clean = value.strip()
        if not is_safe_public_http_url(clean):
            raise ValueError("MCP server URL must be a valid public http(s) URL")
        return clean

    @field_validator("headers")
    @classmethod
    def _validate_headers(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key).strip()
            val = str(raw_val).strip()
            if not key or "\r" in key or "\n" in key or "\r" in val or "\n" in val:
                raise ValueError("Invalid HTTP header name or value in MCP configuration")
            if key.lower() in _FORBIDDEN_MCP_HEADERS:
                raise ValueError(f"Forbidden HTTP header in MCP configuration: '{key}'")
            cleaned[key] = val
        return cleaned


class McpToolDescriptor(BaseModel):
    """Normalized MCP tool bound to its pinned local namespace and wire `raw_name`."""

    model_config = ConfigDict(frozen=True)

    pinned_name: str
    raw_name: str
    server_slug: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class McpServerStatus(BaseModel):
    """Public summary of one registered space MCP server (headers redacted)."""

    model_config = ConfigDict(frozen=True)

    slug: str
    url: str
    tool_loading: Literal["eager", "on_demand"]
    enabled: bool
    tool_count: int = 0


class McpTransport(Protocol):
    """Protocol for Streamable HTTP MCP JSON-RPC 2.0 operations."""

    async def list_tools(self) -> list[dict[str, Any]]: ...

    async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any: ...


class StreamableHttpMcpTransport:
    """JSON-RPC 2.0 over Streamable HTTP transport for multi-tenant SaaS MCP servers."""

    def __init__(
        self,
        config: McpServerConfig,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._client = client

    async def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        url = await validate_public_http_url(self._config.url)
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._config.headers,
        }
        if self._client is not None:
            resp = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._config.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
        else:
            async with httpx.AsyncClient(timeout=self._config.timeout_seconds) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        if isinstance(data, dict) and "error" in data and data["error"]:
            raise RuntimeError(str(data["error"]))
        return data.get("result") if isinstance(data, dict) else data

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self._rpc("tools/list", {})
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return [t for t in result["tools"] if isinstance(t, dict)]
        return []

    async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any:
        return await self._rpc("tools/call", {"name": raw_name, "arguments": arguments})


class McpSpaceRegistry:
    """Tenant-isolated registry with optional BaseStore persistence and atomic two-phase tool refresh."""

    def __init__(self, *, store: BaseStore | None = None, max_spaces: int = 512) -> None:
        self._store = store
        self._max_spaces = max(16, max_spaces)
        self._configs: OrderedDict[str, dict[str, McpServerConfig]] = OrderedDict()
        self._tools: dict[tuple[str, str], dict[str, McpToolDescriptor]] = {}

    def _evict_if_needed(self) -> None:
        while len(self._configs) > self._max_spaces:
            evicted_space, _ = self._configs.popitem(last=False)
            for key in [k for k in self._tools if k[0] == evicted_space]:
                self._tools.pop(key, None)

    async def ahydrate_space(self, space_id: str) -> None:
        """Load persisted MCP server configs and refreshed tools for `space_id` from BaseStore."""
        if self._store is None:
            return
        items = await self._store.asearch(("space_mcp", space_id), limit=50)
        hydrated: dict[str, McpServerConfig] = {}
        for item in items:
            if not isinstance(item.value, Mapping):
                continue
            try:
                cfg = McpServerConfig.model_validate(item.value)
            except ValueError:
                # Skip corrupt persisted entries rather than failing the space list.
                continue
            hydrated[cfg.slug] = cfg
        if hydrated:
            self._configs[space_id] = hydrated
            self._configs.move_to_end(space_id)
            self._evict_if_needed()
        else:
            self._configs.pop(space_id, None)

        tool_items = await self._store.asearch(("space_mcp_tools", space_id), limit=50)
        hydrated_tool_slugs: set[str] = set()
        for item in tool_items:
            slug = str(item.key).strip().lower()
            if slug not in hydrated or not isinstance(item.value, Mapping):
                continue
            raw_tools = item.value.get("tools")
            if not isinstance(raw_tools, list):
                continue
            staged: dict[str, McpToolDescriptor] = {}
            for raw_desc in raw_tools:
                if not isinstance(raw_desc, Mapping):
                    continue
                try:
                    desc = McpToolDescriptor.model_validate(raw_desc)
                except ValueError:
                    # Skip malformed tool descriptor entries while keeping valid tools.
                    continue
                staged[desc.pinned_name] = desc
            self._tools[(space_id, slug)] = staged
            hydrated_tool_slugs.add(slug)

        for key_space, key_slug in [
            k
            for k in self._tools
            if k[0] == space_id
            and (k[1] not in hydrated or (tool_items and k[1] not in hydrated_tool_slugs))
        ]:
            self._tools.pop((key_space, key_slug), None)

    async def aupsert(self, space_id: str, config: McpServerConfig) -> McpServerStatus:
        """Register or update an MCP server and persist it to BaseStore when configured."""
        status = self.upsert(space_id, config)
        if self._store is not None:
            await self._store.aput(
                ("space_mcp", space_id),
                config.slug,
                config.model_dump(mode="json"),
            )
        return status

    async def adelete(self, space_id: str, slug: str) -> bool:
        """Delete an MCP server from both local cache and BaseStore."""
        clean = slug.strip().lower()
        existed = self.delete(space_id, clean)
        if self._store is not None:
            prior = await self._store.aget(("space_mcp", space_id), clean)
            if prior is not None:
                await self._store.adelete(("space_mcp", space_id), clean)
                existed = True
            prior_tools = await self._store.aget(("space_mcp_tools", space_id), clean)
            if prior_tools is not None:
                await self._store.adelete(("space_mcp_tools", space_id), clean)
        return existed

    async def alist_servers(self, space_id: str) -> list[McpServerStatus]:
        """Hydrate from BaseStore and list all registered MCP servers for `space_id`."""
        await self.ahydrate_space(space_id)
        return self.list_servers(space_id)

    async def aget_config(self, space_id: str, slug: str) -> McpServerConfig | None:
        """Look up one MCP server config, hydrating from BaseStore on cache miss."""
        cfg = self.get_config(space_id, slug)
        if cfg is None and self._store is not None:
            await self.ahydrate_space(space_id)
            cfg = self.get_config(space_id, slug)
        return cfg

    def upsert(self, space_id: str, config: McpServerConfig) -> McpServerStatus:
        self._configs.setdefault(space_id, {})[config.slug] = config
        return McpServerStatus(
            slug=config.slug,
            url=config.url,
            tool_loading=config.tool_loading,
            enabled=config.enabled,
            tool_count=len(self._tools.get((space_id, config.slug), {})),
        )

    def delete(self, space_id: str, slug: str) -> bool:
        clean = slug.strip().lower()
        space_configs = self._configs.get(space_id)
        removed = space_configs is not None and space_configs.pop(clean, None) is not None
        if space_configs is not None and not space_configs:
            self._configs.pop(space_id, None)
        self._tools.pop((space_id, clean), None)
        return removed

    def list_servers(self, space_id: str) -> list[McpServerStatus]:
        space_configs = self._configs.get(space_id)
        if not space_configs:
            return []
        return [
            McpServerStatus(
                slug=slug,
                url=cfg.url,
                tool_loading=cfg.tool_loading,
                enabled=cfg.enabled,
                tool_count=len(self._tools.get((space_id, slug), {})),
            )
            for slug, cfg in sorted(space_configs.items())
        ]

    def list_tools(self, space_id: str, slug: str) -> list[McpToolDescriptor]:
        return list(self._tools.get((space_id, slug), {}).values())

    def get_config(self, space_id: str, slug: str) -> McpServerConfig | None:
        space_configs = self._configs.get(space_id)
        return space_configs.get(slug.strip().lower()) if space_configs is not None else None

    async def refresh(
        self,
        space_id: str,
        slug: str,
        transport: McpTransport,
    ) -> list[McpToolDescriptor]:
        """Atomic two-phase swap: fetch & validate all tools first; rollback on collision/error."""
        raw_tools = await transport.list_tools()
        staged: dict[str, McpToolDescriptor] = {}
        for item in raw_tools:
            raw_name = str(item.get("name") or "").strip()
            if not raw_name:
                continue
            pinned = normalize_mcp_tool_name(slug, raw_name)
            if pinned in staged:
                raise ValueError(f"MCP tool name collision on server '{slug}': {pinned}")
            staged[pinned] = McpToolDescriptor(
                pinned_name=pinned,
                raw_name=raw_name,
                server_slug=slug,
                description=str(item.get("description") or "").strip()[:400],
                input_schema=dict(item.get("inputSchema") or {})
                if isinstance(item.get("inputSchema"), Mapping)
                else {},
            )
        self._tools[(space_id, slug)] = staged
        descriptors = list(staged.values())
        if self._store is not None:
            await self._store.aput(
                ("space_mcp_tools", space_id),
                slug,
                {"tools": [d.model_dump(mode="json") for d in descriptors]},
            )
        return descriptors


class _DynamicArgs(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


class _OnDemandCallArgs(BaseModel):
    tool_name: str = Field(
        ..., min_length=1, description="Pinned or raw tool name from load_tools."
    )
    arguments: dict[str, Any] = Field(default_factory=dict)


def build_mcp_langchain_tools(
    descriptors: Sequence[McpToolDescriptor],
    transport: McpTransport,
    *,
    tool_loading: Literal["eager", "on_demand"] = "eager",
    server_slug: str = "",
    secret_values: Sequence[str] = (),
) -> list[BaseTool]:
    """Adapt MCP descriptors into LangChain tools (eager or on-demand proxy) with secret scrubbing."""
    if tool_loading == "on_demand" and server_slug:
        catalog_lines = [f"- {d.pinned_name}: {d.description}" for d in descriptors]
        by_name: dict[str, str] = {}
        for d in descriptors:
            by_name[d.pinned_name] = d.raw_name
            by_name[d.raw_name] = d.raw_name

        async def _load() -> str:
            return "\n".join(catalog_lines) if catalog_lines else "No tools available."

        async def _call(tool_name: str, arguments: dict[str, Any] | None = None) -> str:
            raw = by_name.get(tool_name.strip())
            if raw is None:
                return f"Unknown MCP tool '{tool_name}' on server '{server_slug}'."
            try:
                result = await transport.call_tool(raw, dict(arguments or {}))
                return scrub_mcp_secrets(str(result), secret_values)
            except (httpx.HTTPError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
                # Surface scrubbed MCP tool errors to the model rather than crashing the turn.
                return f"MCP tool error: {scrub_mcp_secrets(str(exc), secret_values)}"

        return [
            StructuredTool.from_function(
                coroutine=_load,
                name=normalize_mcp_tool_name(server_slug, "load_tools"),
                description=f"Inspect available tools on MCP server '{server_slug}'.",
            ),
            StructuredTool.from_function(
                coroutine=_call,
                name=normalize_mcp_tool_name(server_slug, "call_tool"),
                description=f"Invoke a tool discovered on MCP server '{server_slug}'.",
                args_schema=_OnDemandCallArgs,
            ),
        ]

    adapted: list[BaseTool] = []
    for desc in descriptors:
        raw_name = desc.raw_name

        async def _invoke(arguments: dict[str, Any] | None = None, *, _raw: str = raw_name) -> str:
            try:
                result = await transport.call_tool(_raw, dict(arguments or {}))
                return scrub_mcp_secrets(str(result), secret_values)
            except (httpx.HTTPError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
                # Surface scrubbed MCP tool errors to the model rather than crashing the turn.
                return f"MCP tool error: {scrub_mcp_secrets(str(exc), secret_values)}"

        adapted.append(
            StructuredTool.from_function(
                coroutine=_invoke,
                name=desc.pinned_name,
                description=desc.description or f"MCP tool {desc.raw_name} on {desc.server_slug}.",
                args_schema=_DynamicArgs,
            )
        )
    return adapted
