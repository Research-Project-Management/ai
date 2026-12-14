"""SSRF network guards, policy blocklists, and anti-bot / WAF response detection."""

from collections.abc import Callable, Sequence
from typing import Final

from ai.agents.web_search.capabilities.fetch.contracts import BlockedReason
from ai.agents.web_search.capabilities.search.scope import DEFAULT_BLOCKED_DOMAINS
from ai.shared.net.ssrf import validate_public_http_url as _validate_public_http_url

_WAF_SIGNATURES: Final[tuple[str, ...]] = (
    "just a moment...",
    "attention required! | cloudflare",
    "cf-chl-bypass",
    "challenge-platform",
    "verify you are human",
    "enable javascript and cookies to continue",
    "checking your browser before accessing",
)

DnsResolver = Callable[[str], Sequence[str]]


class SsrfBlockedError(ValueError):
    """Raised when a URL targets non-public/local infrastructure or an unsafe scheme."""


async def validate_safe_public_url(
    url: str,
    *,
    dns_resolver: DnsResolver | None = None,
) -> str:
    """Validate scheme, hostname, and resolved IP addresses against SSRF vectors."""
    async_resolver = None
    if dns_resolver is not None:

        async def _wrapped_resolver(host: str) -> list[str]:
            return list(dns_resolver(host))

        async_resolver = _wrapped_resolver

    try:
        return await _validate_public_http_url(
            url,
            resolve_dns=True,
            dns_resolver=async_resolver,
        )
    except ValueError as exc:
        raise SsrfBlockedError(str(exc)) from exc


def detect_bot_challenge(body_text: str, status_code: int) -> BlockedReason | None:
    """Inspect HTTP status codes and response HTML for WAF/CAPTCHA/paywall blocks."""
    if status_code == 429:
        return "rate_limited"
    if status_code in {401, 402, 403}:
        return "paywall_or_forbidden"
    sample = body_text[:8192].lower()
    if any(signature in sample for signature in _WAF_SIGNATURES):
        return "waf_challenge"
    return None


__all__ = [
    "DEFAULT_BLOCKED_DOMAINS",
    "DnsResolver",
    "SsrfBlockedError",
    "detect_bot_challenge",
    "validate_safe_public_url",
]
