"""Resolve user model selection into a secret-free execution binding."""

from __future__ import annotations

from urllib.parse import urlparse

from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.model_binding import ModelBindingRole, ResolvedModelBinding
from ai.shared.llm.catalog import resolve_catalog_entry, resolve_context_window
from ai.shared.llm.factory import ModelRole, resolve_role_model
from ai.shared.llm.override import LLMOverride


def resolve_model_binding(
    config: LLMConfig,
    *,
    role: ModelBindingRole,
    override: LLMOverride | None,
    user_selected: bool,
) -> ResolvedModelBinding:
    """Resolve model/provider metadata without copying secrets into request state."""
    resolved_role: ModelRole = "execution" if role == "agent" else role
    model = (override.model.strip() if override is not None else "") or resolve_role_model(
        config, resolved_role, None
    )
    if override is not None and override.is_byok:
        base_url = override.base_url.strip() or config.base_url.strip()
        provider = urlparse(base_url).hostname or "custom"
        return ResolvedModelBinding(
            source="byok",
            role=role,
            model=model,
            provider=provider,
            context_window=resolve_context_window(model),
            user_selected=user_selected,
        )

    entry = resolve_catalog_entry(model)
    return ResolvedModelBinding(
        source="platform",
        role=role,
        model=model,
        provider=entry.provider if entry is not None else "Flux Gateway",
        catalog_id=entry.id if entry is not None else None,
        context_window=entry.context_window if entry is not None else resolve_context_window(model),
        user_selected=user_selected,
    )


__all__ = ["resolve_model_binding"]
