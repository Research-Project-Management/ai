"""Bounded-concurrency project `.tex`/`.sty` hydration and `.bib` key loading helpers."""

from __future__ import annotations

import asyncio
import logging
from typing import Final

from ai.agents.editor.adapters.gateway.contracts import (
    EditorDocument,
    EditorGatewayError,
)
from ai.agents.editor.capabilities.tools.contracts import EditorToolRuntime
from ai.agents.editor.domain.context.latex_scanner import is_tex_or_sty_path

logger = logging.getLogger(__name__)

MAX_PROJECT_TEX_FETCH: Final[int] = 60
PROJECT_FETCH_CONCURRENCY: Final[int] = 8


async def collect_project_tex_files(
    runtime: EditorToolRuntime,
) -> tuple[dict[str, str], str | None, list[str]]:
    """Hydrate up to 60 `.tex`/`.sty` sources across project files with `Semaphore(8)`."""
    tex_files: dict[str, str] = {}
    root_path: str | None = None
    skipped_files: list[str] = []

    files = []
    if runtime.scope.page_id.strip():
        try:
            files = await runtime.gateway.list_files(runtime.scope, include_content=True)
        except EditorGatewayError as exc:
            logger.warning(
                "list_files failed while collecting project TeX files for page %s: %s",
                runtime.scope.page_id,
                exc,
            )
            files = []

    to_fetch: list[tuple[str, str]] = []
    for f in files:
        clean_path = f.path.strip().replace("\\", "/").lstrip("/") or f.title
        if not is_tex_or_sty_path(clean_path, is_root=f.is_root):
            continue
        if f.is_root:
            root_path = clean_path

        existing = runtime.get_cached_file(file_id=f.id, file_path=clean_path)
        if f.content is not None:
            tex_files[clean_path] = f.content
            if existing is None:
                runtime.put_cached_file(file_id=f.id, file_path=clean_path, content=f.content)
        elif existing is not None:
            tex_files[clean_path] = existing.content
        elif len(to_fetch) < MAX_PROJECT_TEX_FETCH:
            to_fetch.append((f.id, clean_path))
        else:
            skipped_files.append(clean_path)

    if to_fetch:
        sem = asyncio.Semaphore(PROJECT_FETCH_CONCURRENCY)

        async def _fetch_one(fid: str) -> EditorDocument | EditorGatewayError:
            async with sem:
                try:
                    return await runtime.gateway.read_file(runtime.scope, fid)
                except EditorGatewayError as exc:
                    # Return gateway error value so sibling file reads complete cleanly.
                    return exc

        fetched = await asyncio.gather(*(_fetch_one(fid) for fid, _ in to_fetch))
        for (_, clean_path), result in zip(to_fetch, fetched, strict=True):
            if isinstance(result, EditorGatewayError):
                skipped_files.append(clean_path)
                continue
            runtime.put_cached_file(file_id=result.id, file_path=clean_path, content=result.content)
            tex_files[clean_path] = result.content

    for entry in runtime.file_cache.values():
        epath = entry.file_path.strip().replace("\\", "/").lstrip("/")
        if epath and is_tex_or_sty_path(epath):
            tex_files[epath] = entry.content

    return tex_files, root_path, skipped_files


async def ensure_known_cite_keys(runtime: EditorToolRuntime) -> str | None:
    """Populate `runtime.known_cite_keys` from `.bib` entries, recording `bib_fetch_error` on failure."""
    if runtime.known_cite_keys:
        return None
    if runtime.bib_fetch_error is not None:
        return runtime.bib_fetch_error
    if not (runtime.scope.space_id.strip() or runtime.scope.page_id.strip()):
        return None
    try:
        bib_entries = await runtime.gateway.list_citations(runtime.scope, limit=500)
    except EditorGatewayError as exc:
        logger.warning(
            "Failed to load project citations (space=%s, page=%s): %s",
            runtime.scope.space_id,
            runtime.scope.page_id,
            exc,
        )
        err_msg = f"Could not load project .bib entries ({exc.detail})."
        runtime.bib_fetch_error = err_msg
        return err_msg
    for bib in bib_entries:
        runtime.known_cite_keys.add(bib.key)
    runtime.bib_fetch_error = None
    return None


__all__ = [
    "MAX_PROJECT_TEX_FETCH",
    "PROJECT_FETCH_CONCURRENCY",
    "collect_project_tex_files",
    "ensure_known_cite_keys",
]
