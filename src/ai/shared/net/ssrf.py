"""Canonical SSRF protection for all outbound public HTTP(S) URLs."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

DnsResolver = Callable[[str], Awaitable[list[str]]]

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


def is_unsafe_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is private, loopback, CGNAT, link-local, or non-global."""
    mapped = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) else None
    if mapped is not None and is_unsafe_ip(mapped):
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


def _check_static_url(raw_url: str) -> tuple[str, str]:
    """Validate URL syntax, scheme, credentials, port, hostname, and literal IP; return (clean_url, host)."""
    clean = raw_url.strip()
    try:
        parsed = urlsplit(clean)
    except ValueError as exc:
        raise ValueError("Invalid URL syntax") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("URL scheme must be http or https")
    if not parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError("URL must have a valid host and must not embed credentials")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc

    raw_host = parsed.hostname
    if not raw_host or "%" in raw_host:
        raise ValueError("URL hostname is missing or contains forbidden characters")
    host = raw_host.strip().rstrip(".").lower()
    if not host:
        raise ValueError("URL hostname is empty")
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ValueError(f"Blocked internal hostname: {host}")

    try:
        ip_addr = ipaddress.ip_address(host)
    except ValueError:
        # Must be a multi-label public DNS name (rejects single-label Docker service names
        # like `ai-qdrant` and integer/hex/octal IPv4 literals whose TLD is numeric).
        labels = host.split(".")
        if len(labels) < 2 or any(not label for label in labels) or labels[-1].isdigit():
            raise ValueError(f"Hostname must be a valid public domain: {host}") from None
        return clean, host

    if is_unsafe_ip(ip_addr):
        raise ValueError(f"Blocked private or non-global IP: {host}")
    return clean, host


def is_safe_public_http_url(raw_url: str) -> bool:
    """Synchronous SSRF check for user-supplied HTTP(S) endpoints (BYOK, MCP, etc.)."""
    try:
        _check_static_url(raw_url)
    except ValueError:
        # Any validation error means the URL is unsafe or malformed.
        return False
    return True


async def _default_dns_resolver(host: str) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos if info[4]]


async def validate_public_http_url(
    raw_url: str,
    *,
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> str:
    """Async SSRF check with optional DNS resolution to prevent DNS-rebinding to private IPs."""
    clean, host = _check_static_url(raw_url)
    if not resolve_dns:
        return clean

    try:
        ipaddress.ip_address(host)
        return clean
    except ValueError:
        # Host is a DNS name, not an IP literal — resolve it and verify all returned IPs.
        pass

    resolver = dns_resolver or _default_dns_resolver
    try:
        ips = await resolver(host)
    except OSError as exc:
        raise ValueError(f"DNS resolution failed for {host}") from exc
    if not ips:
        raise ValueError(f"DNS resolution returned no addresses for {host}")
    for ip_text in ips:
        try:
            addr = ipaddress.ip_address(ip_text)
        except ValueError as exc:
            raise ValueError(f"Invalid resolved IP address: {ip_text}") from exc
        if is_unsafe_ip(addr):
            raise ValueError(f"Hostname {host} resolved to private/non-global IP {ip_text}")
    return clean
