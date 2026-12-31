"""Per-request BYOK (Bring Your Own Key) and SSRF-safe custom endpoint override helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from typing import Any

from pydantic import BaseModel, ConfigDict, SecretStr

from ai.shared.contracts.identity.space import safe_reset_contextvar
from ai.shared.net.ssrf import is_safe_public_http_url


class LLMOverride(BaseModel):
    """Per-request BYOK (Bring Your Own Key) and custom model override descriptor."""

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr
    credential_id: str = ""
    model: str = ""
    base_url: str = ""
    is_byok: bool = True

    def key_fingerprint(self) -> str:
        """Return a non-reversible identifier suitable for quota keys and telemetry."""
        if self.credential_id.strip():
            return sha256(self.credential_id.strip().encode("utf-8")).hexdigest()[:24]
        digest = sha256(self.api_key.get_secret_value().encode("utf-8")).hexdigest()
        return digest[:24]


_ACTIVE_LLM_OVERRIDE: ContextVar[LLMOverride | None] = ContextVar(
    "flux_active_llm_override",
    default=None,
)


def get_llm_override() -> LLMOverride | None:
    """Return the active request's BYOK LLMOverride (None if using platform keys)."""
    return _ACTIVE_LLM_OVERRIDE.get()


def is_safe_llm_base_url(raw_url: str) -> bool:
    """Validate that a user-supplied BYOK `base_url` targets a safe public HTTP(S) origin."""
    return is_safe_public_http_url(raw_url)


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
    credential_id = str(raw.get("credential_id") or "").strip()
    base_url = str(raw.get("base_url") or "").strip()
    if base_url and not is_safe_llm_base_url(base_url):
        raise ValueError("BYOK llm_override.base_url must target a safe public HTTP(S) origin")
    return LLMOverride(
        api_key=SecretStr(api_key),
        credential_id=credential_id,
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
        safe_reset_contextvar(_ACTIVE_LLM_OVERRIDE, token)
