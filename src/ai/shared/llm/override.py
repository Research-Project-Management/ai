"""Per-request BYOK (Bring Your Own Key) and SSRF-safe custom endpoint override helpers."""

from __future__ import annotations

import ipaddress
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, SecretStr

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "host.docker.internal",
        "gateway.docker.internal",
        "metadata.google.internal",
    }
)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")


class LLMOverride(BaseModel):
    """Per-request BYOK (Bring Your Own Key) and custom model override descriptor."""

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr
    model: str = ""
    base_url: str = ""
    is_byok: bool = True


_ACTIVE_LLM_OVERRIDE: ContextVar[LLMOverride | None] = ContextVar(
    "flux_active_llm_override",
    default=None,
)


def get_llm_override() -> LLMOverride | None:
    """Return the active request's BYOK LLMOverride (None if using platform keys)."""
    return _ACTIVE_LLM_OVERRIDE.get()


def _is_unsafe_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) else None
    if mapped is not None and _is_unsafe_ip(mapped):
        return True
    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
        return True
    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def is_safe_llm_base_url(raw_url: str) -> bool:
    """Validate that a user-supplied BYOK `base_url` targets a safe public HTTP(S) origin."""
    try:
        parsed = urlsplit(raw_url.strip())
    except ValueError:
        # Malformed URL syntax (e.g. invalid IPv6 bracket) is rejected as unsafe.
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc or parsed.username is not None or parsed.password is not None:
        return False
    try:
        _ = parsed.port
    except ValueError:
        # Out-of-range or non-numeric port in netloc is rejected as unsafe.
        return False

    raw_host = parsed.hostname
    if not raw_host or "%" in raw_host:
        return False
    host = raw_host.strip().rstrip(".").lower()
    if not host:
        return False
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOST_SUFFIXES):
        return False

    try:
        ip_addr = ipaddress.ip_address(host)
    except ValueError:
        # Must be a multi-label public DNS name (rejects single-label Docker service names
        # like `ai-qdrant` as well as integer/hex/octal IPv4 literals whose TLD is numeric).
        if "." not in host:
            return False
        labels = host.split(".")
        return all(bool(label) for label in labels) and not labels[-1].isdigit()

    return not _is_unsafe_ip(ip_addr)


def parse_llm_override(raw_context: dict[str, Any] | None) -> LLMOverride | None:
    """Extract a validated LLMOverride from `context['llm_override']` if present and non-empty."""
    if not isinstance(raw_context, dict):
        return None
    raw = raw_context.get("llm_override")
    if not isinstance(raw, dict):
        return None
    api_key = str(raw.get("api_key") or "").strip()
    if not api_key:
        return None
    model = str(raw.get("model") or "").strip()
    base_url = str(raw.get("base_url") or "").strip()
    if base_url and not is_safe_llm_base_url(base_url):
        return None
    return LLMOverride(
        api_key=SecretStr(api_key),
        model=model,
        base_url=base_url,
    )


@contextmanager
def bind_llm_override(override: LLMOverride | None) -> Iterator[None]:
    """Bind a per-request BYOK LLMOverride into the active async ContextVar."""
    token = _ACTIVE_LLM_OVERRIDE.set(override)
    try:
        yield
    finally:
        _ACTIVE_LLM_OVERRIDE.reset(token)
