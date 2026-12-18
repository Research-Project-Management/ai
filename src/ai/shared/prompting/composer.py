"""Deterministic prompt composition with section ordering and content hashing."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any, Self, TypeVar, cast

from langchain_core.messages import SystemMessage

from ai.shared.prompting.contracts import (
    PromptDefinition,
    PromptMetadata,
    RenderedPrompt,
)
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY

_PromptBuilder = TypeVar("_PromptBuilder", bound=Callable[..., str])


class VersionedPromptText(str):
    """String-compatible prompt value carrying render metadata to the message seam."""

    def __new__(cls, text: str, metadata: PromptMetadata) -> Self:
        value = super().__new__(cls, text)
        value.metadata = metadata
        return value

    metadata: PromptMetadata


def build_prompt_message(prompt: str, *, suffix: str | None = None) -> SystemMessage:
    """Create a system message and preserve prompt metadata when available.

    ``suffix`` is used for bounded retry instructions. Keeping it at this seam
    prevents retry messages from dropping the registry metadata attached to the
    original production prompt.
    """
    metadata = getattr(prompt, "metadata", None)
    additional_kwargs = metadata.model_dump() if isinstance(metadata, PromptMetadata) else {}
    content = str(prompt)
    if suffix:
        content = f"{content}\n\n{suffix.strip()}"
    return SystemMessage(content=content, additional_kwargs=additional_kwargs)


def versioned_text(rendered: RenderedPrompt) -> VersionedPromptText:
    """Expose a rendered prompt as a string-compatible value with metadata."""
    return VersionedPromptText(rendered.text, rendered.metadata)


class PromptComposer:
    """Compose trusted instructions before volatile data and return trace metadata."""

    def compose(
        self,
        definition: PromptDefinition,
        *,
        sections: Mapping[str, str] | Sequence[tuple[str, str]],
        token_budget: int | None = None,
        attributes: Mapping[str, object] | None = None,
    ) -> RenderedPrompt:
        ordered = sections.items() if isinstance(sections, Mapping) else sections
        normalized = [
            (name.strip(), value.strip())
            for name, value in ordered
            if name.strip() and value.strip()
        ]
        text = "\n\n".join(value for _, value in normalized)
        prompt_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        metadata = PromptMetadata(
            prompt_id=definition.prompt_id,
            version=definition.version,
            prompt_hash=prompt_hash,
            owner=definition.owner,
            purpose=definition.purpose,
            use_case=definition.use_case,
            model_profile=definition.model_profile,
            input_contract=definition.input_contract,
            output_schema=definition.output_schema,
            eval_suite=definition.eval_suite,
            risk_level=definition.risk_level,
            section_names=tuple(name for name, _ in normalized),
            token_budget=token_budget,
            attributes=dict(attributes or {}),
        )
        return RenderedPrompt(text=text, metadata=metadata)


def versioned_prompt(prompt_id: str) -> Callable[[_PromptBuilder], _PromptBuilder]:
    """Decorate a prompt builder so every rendered agent prompt gets registry metadata."""

    def decorate(builder: _PromptBuilder) -> _PromptBuilder:
        @wraps(builder)
        def wrapped(*args: Any, **kwargs: Any) -> str:
            rendered = PromptComposer().compose(
                DEFAULT_PROMPT_REGISTRY.get(prompt_id),
                sections=(("rendered", builder(*args, **kwargs)),),
            )
            return VersionedPromptText(rendered.text, rendered.metadata)

        return cast(_PromptBuilder, wrapped)

    return decorate


__all__ = [
    "PromptComposer",
    "VersionedPromptText",
    "build_prompt_message",
    "versioned_prompt",
    "versioned_text",
]
