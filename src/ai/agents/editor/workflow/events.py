"""Editor tool events: shared tool telemetry plus live patch previews."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from ai.shared.workflow.events import (
    PATCH_PREVIEW,
    LangGraphToolEvents,
    NullToolEvents,
)


class LangGraphEditorEvents(LangGraphToolEvents):
    """Tool events plus `editor.patch_preview` for downstream SSE translation."""

    def __init__(self) -> None:
        super().__init__("editor_agent")

    async def emit_patch_preview(
        self,
        patch: BaseModel | Mapping[str, Any],
        total_patches: int,
        config: RunnableConfig,
    ) -> None:
        serialized = (
            patch.model_dump(mode="json") if isinstance(patch, BaseModel) else dict(patch)
        )
        await self.dispatch(
            PATCH_PREVIEW,
            {"patch": serialized, "total_patches": total_patches},
            config,
        )


class NullEditorEvents(NullToolEvents):
    """No-op publisher for isolated non-streaming unit tests."""

    async def emit_patch_preview(
        self,
        patch: BaseModel | Mapping[str, Any],
        total_patches: int,
        config: RunnableConfig,
    ) -> None:
        del patch, total_patches, config
