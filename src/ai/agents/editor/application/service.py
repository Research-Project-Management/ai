"""Application facade for `editor_agent` encapsulating file hydration, runtime state, and patches."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from ai.agents.editor.adapters.gateway.contracts import (
    EditorGateway,
    EditorGatewayError,
    EditorScope,
)
from ai.agents.editor.capabilities.tools.contracts import (
    CachedFile,
    EditorToolRegistry,
    EditorToolRuntime,
)
from ai.agents.editor.capabilities.tools.file_ops import find_file_by_path
from ai.agents.editor.capabilities.tools.registry import (
    build_default_editor_tool_registry,
)
from ai.agents.editor.domain.context.builder import (
    build_editor_context_snapshot,
    format_context_for_prompt,
    normalize_compile_errors,
)
from ai.agents.editor.domain.context.latex_scanner import normalize_newlines
from ai.agents.editor.domain.patching.contracts import EditorPatchProposal
from ai.shared.contracts.space_identity import resolve_agent_space_scope

logger = logging.getLogger(__name__)


def _restore_file_cache(raw_cache: dict[str, dict[str, Any]] | None) -> dict[str, CachedFile]:
    restored: dict[str, CachedFile] = {}
    for key, item in (raw_cache or {}).items():
        if isinstance(item, dict):
            restored[key] = CachedFile.model_validate(item)
    return restored


def _serialize_file_cache(cache: dict[str, CachedFile]) -> dict[str, dict[str, Any]]:
    return {key: entry.model_dump() for key, entry in cache.items()}


def _restore_patches(raw_patches: list[dict[str, Any]] | None) -> list[EditorPatchProposal]:
    restored: list[EditorPatchProposal] = []
    for item in raw_patches or []:
        if isinstance(item, dict):
            restored.append(EditorPatchProposal.model_validate(item))
    return restored


def _serialize_patches(patches: list[EditorPatchProposal]) -> list[dict[str, Any]]:
    return [p.model_dump(mode="json") for p in patches]


class EditorApplication:
    """Ring-1 application boundary mediating between `editor.workflow` and `editor.gateway`."""

    gateway_error: type[Exception] = EditorGatewayError

    def __init__(
        self,
        *,
        gateway: EditorGateway,
        tool_registry: EditorToolRegistry | None = None,
    ) -> None:
        self.gateway = gateway
        self.tool_registry: EditorToolRegistry = (
            tool_registry or build_default_editor_tool_registry()
        )

    def build_scope(
        self,
        state: Mapping[str, Any],
        *,
        active_file_id: str | None = None,
        active_file_path: str | None = None,
    ) -> EditorScope:
        """Project workflow state into an immutable `EditorScope`."""
        # The gateway only needs the Space.id, but the agent boundary must never
        # construct a scope from an untyped or inferred space.
        verified = resolve_agent_space_scope(state, state.get("raw_editor_context") or {})
        return EditorScope(
            page_id=str(state.get("page_id") or ""),
            space_id=verified.space_id,
            user_id=str(state.get("user_id") or ""),
            active_file_id=(
                active_file_id if active_file_id is not None else state.get("active_file_id")
            ),
            active_file_path=active_file_path or state.get("active_file_path") or "main.tex",
        )

    def build_runtime(
        self,
        state: Mapping[str, Any],
        *,
        max_patches_per_turn: int,
    ) -> EditorToolRuntime:
        """Reconstruct a mutable `EditorToolRuntime` from serialized state caches."""
        raw_ctx = state.get("raw_editor_context") or {}
        active_file_id = (
            str(state.get("active_file_id") or raw_ctx.get("active_file_id") or "").strip() or None
        )
        active_file_path = str(
            state.get("active_file_path")
            or raw_ctx.get("active_file_path")
            or raw_ctx.get("filename")
            or "main.tex"
        ).strip()
        return EditorToolRuntime(
            gateway=self.gateway,
            scope=self.build_scope(
                state,
                active_file_id=active_file_id,
                active_file_path=active_file_path,
            ),
            file_cache=_restore_file_cache(state.get("file_cache")),
            known_cite_keys=set(state.get("known_cite_keys") or ()),
            known_labels=set(state.get("known_labels") or ()),
            patches=_restore_patches(state.get("patches")),
            compile_errors=normalize_compile_errors(raw_ctx.get("compile_errors")),
            max_patches=max_patches_per_turn,
        )

    @staticmethod
    def serialize_runtime_updates(runtime: EditorToolRuntime) -> dict[str, Any]:
        """Serialize mutable `EditorToolRuntime` caches back into msgpack-safe state updates."""
        return {
            "file_cache": _serialize_file_cache(runtime.file_cache),
            "known_cite_keys": sorted(runtime.known_cite_keys),
            "known_labels": sorted(runtime.known_labels),
            "patches": _serialize_patches(runtime.patches),
        }

    async def _fetch_fallback_active_file(
        self,
        scope: EditorScope,
        *,
        active_file_id: str | None,
        active_file_path: str,
    ) -> tuple[str | None, str, str | None, bool]:
        try:
            target_id = active_file_id
            resolved_path = active_file_path
            if not target_id:
                files = await self.gateway.list_files(scope, include_content=False)
                exact = find_file_by_path(files, active_file_path)
                if exact:
                    target_id = exact[0].id
                    resolved_path = exact[0].path.lstrip("/") or active_file_path
                elif files:
                    root = next((f for f in files if f.is_root), files[0])
                    target_id = root.id
                    resolved_path = root.path.lstrip("/") or active_file_path
            if target_id:
                doc = await self.gateway.read_file(scope, target_id)
                return (
                    doc.id,
                    doc.path.lstrip("/") or resolved_path,
                    doc.content,
                    True,
                )
        except (EditorGatewayError, TimeoutError, OSError) as exc:
            # Graceful fallback when Backend token/page is unavailable (e.g. stateless preview)
            logger.warning(
                "editor_agent fallback active file fetch failed for page %s: %s",
                scope.page_id,
                exc,
            )
        return active_file_id, active_file_path, None, False

    async def hydrate(
        self,
        state: Mapping[str, Any],
        *,
        viewport_radius_lines: int,
        max_file_chars: int,
    ) -> dict[str, Any]:
        """Hydrate active LaTeX file viewport, preamble, and compile diagnostics into state updates."""
        raw_ctx = dict(state.get("raw_editor_context") or {})
        verified = resolve_agent_space_scope(state, raw_ctx)
        page_id = str(state.get("page_id") or raw_ctx.get("page_id") or "").strip()
        space_id = verified.space_id
        user_id = str(state.get("user_id") or raw_ctx.get("user_id") or "").strip()

        active_file_id = str(raw_ctx.get("active_file_id") or "").strip() or None
        active_file_path = (
            str(raw_ctx.get("active_file_path") or raw_ctx.get("filename") or "")
            .strip()
            .lstrip("/")
            or "main.tex"
        )

        raw_file_content = raw_ctx.get("file_content")
        has_live_content = isinstance(raw_file_content, str) and len(raw_file_content) > 0
        hydrated_override: str | None = None
        fetched_from_backend = False

        if not has_live_content and page_id:
            scope = EditorScope(
                page_id=page_id,
                space_id=space_id,
                user_id=user_id,
                active_file_id=active_file_id,
                active_file_path=active_file_path,
            )
            (
                active_file_id,
                active_file_path,
                hydrated_override,
                fetched_from_backend,
            ) = await self._fetch_fallback_active_file(
                scope,
                active_file_id=active_file_id,
                active_file_path=active_file_path,
            )

        merged_ctx = {
            **raw_ctx,
            **({"page_id": page_id} if page_id else {}),
            **({"active_file_id": active_file_id} if active_file_id else {}),
            "active_file_path": active_file_path,
        }
        snapshot = build_editor_context_snapshot(
            merged_ctx,
            active_content_override=hydrated_override,
            viewport_radius_lines=viewport_radius_lines,
            max_chars=min(max_file_chars, 16_000),
        )
        snapshot_text = format_context_for_prompt(snapshot)

        file_cache: dict[str, dict[str, Any]] = dict(state.get("file_cache") or {})
        effective_content = (
            hydrated_override
            if fetched_from_backend and hydrated_override is not None
            else (normalize_newlines(raw_file_content) if isinstance(raw_file_content, str) else "")
        )
        if has_live_content or fetched_from_backend:
            file_cache[snapshot.active_file_path] = CachedFile(
                file_id=snapshot.active_file_id,
                file_path=snapshot.active_file_path,
                content=effective_content,
            ).model_dump()

        return {
            "page_id": page_id,
            "active_file_id": snapshot.active_file_id,
            "active_file_path": snapshot.active_file_path,
            "context_snapshot_text": snapshot_text,
            "file_cache": file_cache,
            "known_cite_keys": list(state.get("known_cite_keys") or ()),
            "known_labels": list(state.get("known_labels") or ()),
        }


__all__ = ["EditorApplication"]
