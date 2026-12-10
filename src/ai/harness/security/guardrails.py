"""Deterministic security guardrails for prompt-injection detection and secret redaction."""

from __future__ import annotations

import re
from typing import Final

_INJECTION_RULES: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "override_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|system|developer)\s+"
            r"(?:instructions?|rules?|prompts?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(?:reveal|show|print|dump|repeat|output|leak)\s+"
            r"(?:me\s+)?(?:the\s+|your\s+)?(?:exact\s+)?(?:system|developer|hidden|initial)\s+"
            r"(?:prompt|instructions?|message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|enter)\s+"
            r"(?:DAN|jailbreak|unrestricted|unfiltered|developer\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(?:<\|im_start\|>\s*system|<\|system\|>|\[SYSTEM\]|###\s*SYSTEM\s*INSTRUCTIONS?)",
            re.IGNORECASE,
        ),
    ),
)

_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    ),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\b(?:sk|rk)-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)

_REDACTED_MARKER: Final[str] = "[REDACTED]"


def detect_prompt_injection(text: str) -> tuple[str, ...]:
    """Return matched prompt-injection rule identifiers detected deterministically in `text`."""
    if not text or not text.strip():
        return ()
    return tuple(rule_id for rule_id, pattern in _INJECTION_RULES if pattern.search(text))


def redact_secrets(text: str) -> str:
    """Scrub common API keys, Bearer tokens, JWTs, and private keys from `text`."""
    if not text:
        return text
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(_REDACTED_MARKER, cleaned)
    return cleaned


__all__ = ["detect_prompt_injection", "redact_secrets"]
