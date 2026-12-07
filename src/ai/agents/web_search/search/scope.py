"""Domain allow/block scoping and URL canonicalization shared across search, fetch, and ranking."""

import re
from typing import Final
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

DEFAULT_BLOCKED_DOMAINS: Final[frozenset[str]] = frozenset(
    {
        "sci-hub.se",
        "sci-hub.st",
        "sci-hub.ru",
        "sci-hub.mksa.top",
        "coursehero.com",
    }
)

_ARXIV_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"v\d+$")
_TRACKING_PARAM_PREFIXES: Final[tuple[str, ...]] = ("utm_", "mtm_", "pk_")
_TRACKING_PARAMS: Final[frozenset[str]] = frozenset(
    {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "ref", "source"}
)


def canonicalize_url(raw_url: str) -> str:
    """Normalize scheme, host, tracking parameters, and trailing slash."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "https").lower()
    netloc = (parsed.netloc or "").lower()
    if (scheme == "http" and netloc.endswith(":80")) or (
        scheme == "https" and netloc.endswith(":443")
    ):
        netloc = netloc.rsplit(":", 1)[0]

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith(_TRACKING_PARAM_PREFIXES)
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def strip_arxiv_version(arxiv_id: str) -> str:
    """Strip trailing version suffix (e.g. `v2`) from a normalized arXiv identifier."""
    return _ARXIV_VERSION_RE.sub("", arxiv_id.strip().lower())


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
