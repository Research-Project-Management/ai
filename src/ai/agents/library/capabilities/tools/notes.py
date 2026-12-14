"""Literature note persistence tool (`save_note`) for `library_agent`."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ai.agents.library.adapters.gateway.contracts import LibraryGateway, LibraryScope
from ai.agents.library.adapters.gateway.journal import record_note_created_undo
from ai.agents.library.capabilities.tools.contracts import LibraryToolSpec, ToolResult


class SaveNoteArgs(BaseModel):
    content_md: str = Field(..., min_length=1)
    item_id: str | None = None
    note_id: str | None = None
    title: str | None = None
    tags: list[str] | None = None


def _extract_note_id(data: dict[str, Any]) -> str:
    raw_id = data.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    nested = data.get("note")
    if isinstance(nested, dict):
        sub_id = nested.get("id")
        if isinstance(sub_id, str) and sub_id.strip():
            return sub_id.strip()
    return ""


async def _handle_save_note(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: SaveNoteArgs,
) -> ToolResult:
    data = await gateway.write.save_note(
        scope,
        note_id=args.note_id,
        item_id=args.item_id,
        title=args.title,
        content_md=args.content_md,
        tags=args.tags,
    )
    if not (args.note_id and args.note_id.strip()):
        record_note_created_undo(
            scope,
            note_id=_extract_note_id(data),
            title=args.title,
        )
    return ToolResult(tool="save_note", status="ok", data=data)


def build_note_tools() -> tuple[LibraryToolSpec, ...]:
    """Build safe_write literature note tools."""
    return (
        LibraryToolSpec(
            name="save_note",
            description="Create or update a Markdown literature note in the library (optionally attached to item_id).",
            args_schema=SaveNoteArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_save_note,
        ),
    )
