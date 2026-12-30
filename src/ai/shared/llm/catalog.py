"""Platform-managed LLM Model Catalog whitelist and context selector resolution."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.override import LLMOverride

logger = logging.getLogger(__name__)

ModelTier = Literal["auto", "fast", "balanced", "pro"]


class ModelCatalogEntry(BaseModel):
    """Public metadata for a user-selectable model option (never exposes secrets)."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    provider: str
    tier: ModelTier
    context_window: int = 128_000
    is_default: bool = False
    user_selectable: bool = True
    allowed_roles: tuple[str, ...] = ("default", "execution")
    capabilities: tuple[str, ...] = ()
    supports_tools: bool = True
    supports_reasoning: bool = False
    input_cost_per_1k_usd: float | None = Field(default=None, ge=0.0)
    cached_input_cost_per_1k_usd: float | None = Field(default=None, ge=0.0)
    output_cost_per_1k_usd: float | None = Field(default=None, ge=0.0)


DEFAULT_CATALOG: tuple[ModelCatalogEntry, ...] = (
    ModelCatalogEntry(
        id="auto",
        label="Auto",
        provider="Flux Gateway",
        tier="auto",
        context_window=128_000,
        is_default=True,
    ),
    ModelCatalogEntry(
        id="gemini-2.5-flash",
        label="Gemini 2.5 Flash",
        provider="Google",
        tier="fast",
        context_window=1_000_000,
    ),
    ModelCatalogEntry(
        id="gemini-2.5-pro",
        label="Gemini 2.5 Pro",
        provider="Google",
        tier="pro",
        context_window=1_000_000,
    ),
    ModelCatalogEntry(
        id="deepseek-v4-flash",
        label="DeepSeek V4 Flash",
        provider="DeepSeek",
        tier="fast",
        context_window=128_000,
    ),
    ModelCatalogEntry(
        id="deepseek-v4-pro",
        label="DeepSeek V4 Pro",
        provider="DeepSeek",
        tier="balanced",
        context_window=128_000,
    ),
    ModelCatalogEntry(
        id="claude-haiku-4-5",
        label="Claude Haiku 4.5",
        provider="Anthropic",
        tier="fast",
        context_window=200_000,
    ),
    ModelCatalogEntry(
        id="claude-sonnet-4-6",
        label="Claude Sonnet 4.6",
        provider="Anthropic",
        tier="pro",
        context_window=200_000,
    ),
)


@lru_cache(maxsize=4)
def _parse_catalog_json(raw: str) -> tuple[ModelCatalogEntry, ...]:
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("LLM_MODEL_CATALOG_JSON must be a non-empty JSON array")
        return tuple(ModelCatalogEntry.model_validate(item) for item in parsed)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        logger.warning("Invalid LLM_MODEL_CATALOG_JSON, falling back to DEFAULT_CATALOG: %s", exc)
        return DEFAULT_CATALOG


def _load_active_catalog(config: LLMConfig | None = None) -> tuple[ModelCatalogEntry, ...]:
    active_cfg = config if config is not None else LLMConfig()
    raw = active_cfg.model_catalog_json.strip()
    if not raw:
        return DEFAULT_CATALOG
    return _parse_catalog_json(raw)


def list_model_catalog() -> list[ModelCatalogEntry]:
    """Return ordered list of selectable models exposed to backend/frontend."""
    return list(_load_active_catalog())


def _resolve_selectable_id(raw_model_id: str) -> str | None:
    """Resolve `raw_model_id` strictly against active non-auto catalog IDs."""
    clean = raw_model_id.strip()
    if not clean or clean.lower() == "auto":
        return None
    by_lower = {
        entry.id.lower(): entry.id for entry in _load_active_catalog() if entry.id != "auto"
    }
    return by_lower.get(clean.lower())


def resolve_catalog_entry(raw_model_id: str | None) -> ModelCatalogEntry | None:
    """Return the public catalog entry for a selectable model, excluding `auto`."""
    resolved = _resolve_selectable_id(raw_model_id or "")
    if resolved is None:
        return None
    return next((entry for entry in _load_active_catalog() if entry.id == resolved), None)


def estimate_model_cost(
    model_id: str | None,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
) -> float | None:
    """Estimate one call's USD cost from configured catalog pricing."""
    entry = resolve_catalog_entry(model_id)
    if entry is None or entry.input_cost_per_1k_usd is None or entry.output_cost_per_1k_usd is None:
        return None
    total_input = max(0, int(input_tokens))
    cached = min(total_input, max(0, int(cached_input_tokens)))
    uncached = total_input - cached
    cached_rate = entry.cached_input_cost_per_1k_usd
    if cached and cached_rate is None:
        return None
    cost = (uncached / 1000.0) * entry.input_cost_per_1k_usd
    if cached:
        if cached_rate is None:
            return None
        cost += (cached / 1000.0) * cached_rate
    cost += (max(0, int(output_tokens)) / 1000.0) * entry.output_cost_per_1k_usd
    return round(cost, 8)


def resolve_user_model(
    raw_model_id: str | None, *, role: str = "default"
) -> ModelCatalogEntry | None:
    """Validate a user-selected catalog model and return its public policy metadata."""
    clean = (raw_model_id or "").strip()
    if not clean or clean.lower() == "auto":
        return None
    entry = resolve_catalog_entry(clean)
    if entry is None or not entry.user_selectable:
        raise ValueError(f"Unknown or unavailable model '{clean}'")
    if role not in entry.allowed_roles:
        raise ValueError(f"Model '{clean}' is not available for role '{role}'")
    return entry


def resolve_context_window(model_id: str | None, *, default: int = 128_000) -> int:
    """Resolve the advertised context window (tokens) for `model_id`, falling back to `default`."""
    resolved = _resolve_selectable_id(model_id or "")
    if resolved is None:
        return default
    for entry in _load_active_catalog():
        if entry.id == resolved:
            return entry.context_window
    return default


def resolve_catalog_override(
    model_id: str | None,
    config: LLMConfig,
) -> LLMOverride | None:
    """Resolve explicit top-level `model_id` against the whitelist into a platform-key `LLMOverride`."""
    resolved_id = _resolve_selectable_id(model_id or "")
    if resolved_id is None:
        return None
    # Catalog selection executes through the default role. Production uses the
    # role-specific key as the source of truth; the shared pool remains a test
    # and legacy fallback handled by `role_api_key_pool`.
    key_pool = config.role_api_key_pool("default")
    if not key_pool:
        return None
    return LLMOverride(
        api_key=key_pool[0],
        model=resolved_id,
        base_url=config.base_url.strip(),
        is_byok=False,
    )
