"""Domain allow/block scoping shared by every search provider and fetch stage."""

from urllib.parse import urlparse

from ai.agents.web_search.fetch.security import DEFAULT_BLOCKED_DOMAINS


def apply_site_operators(
    raw_query: str,
    *,
    allowed_domains: tuple[str, ...],
    blocked_domains: tuple[str, ...],
) -> str:
    """Append search engine `site:` / `-site:` clauses when domain filters are active."""
    base = raw_query.strip()
    if allowed_domains:
        clauses = " OR ".join(f"site:{domain}" for domain in allowed_domains[:8])
        return f"({base}) ({clauses})" if len(allowed_domains) > 1 else f"{base} {clauses}"
    if blocked_domains:
        exclusions = " ".join(f"-site:{domain}" for domain in blocked_domains[:8])
        return f"{base} {exclusions}"
    return base


def _host_matches(host: str, domain: str) -> bool:
    clean = domain.strip(".").lower()
    if not clean:
        return False
    return host == clean or host.endswith(f".{clean}")


def url_matches_domain_scope(
    url: str,
    *,
    allowed_domains: tuple[str, ...],
    blocked_domains: tuple[str, ...],
) -> bool:
    """Enforce allowed/blocked domain boundaries independently of engine quirks."""
    host = (urlparse(url).hostname or "").strip(".").lower()
    if not host:
        return False
    if blocked_domains and any(_host_matches(host, domain) for domain in blocked_domains):
        return False
    if allowed_domains:
        return any(_host_matches(host, domain) for domain in allowed_domains)
    return True


def is_url_in_scope(
    url: str,
    *,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
    default_blocked_domains: frozenset[str] = DEFAULT_BLOCKED_DOMAINS,
) -> bool:
    """Verify URL passes global policy blocklist AND caller allowed/blocked domain scope."""
    if default_blocked_domains and not url_matches_domain_scope(
        url,
        allowed_domains=(),
        blocked_domains=tuple(default_blocked_domains),
    ):
        return False
    if allowed_domains or blocked_domains:
        return url_matches_domain_scope(
            url,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
    return True
