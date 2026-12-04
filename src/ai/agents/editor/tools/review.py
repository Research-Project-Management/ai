"""HITL-gated Track Changes review suggestion write tool."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.editor.context.latex_scanner import normalize_newlines
from ai.agents.editor.patching.matcher import find_unique_anchor, offset_span_to_line_col
from ai.agents.editor.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)
from ai.agents.editor.tools.file_ops import resolve_and_cache_file


class CreateReviewSuggestionArgs(BaseModel):
    file_path: str | None = Field(
        default=None,
        description="Target page file path (defaults to active file).",
    )
    file_id: str | None = Field(default=None, description="Optional target document UUID.")
    change_type: Literal["insert", "delete"] = Field(
        default="insert",
        description="Track Changes operation: 'insert' after anchor or 'delete' anchor span.",
    )
    search_text: str = Field(
        ...,
        min_length=1,
        description="Verbatim anchor text in the target file.",
    )
    suggested_text: str = Field(
        default="",
        description="Text to insert immediately after `search_text` when `change_type='insert'`.",
    )
    rationale: str = Field(default="", description="Optional note explaining why.")


async def handle_create_review_suggestion(
    runtime: EditorToolRuntime,
    args: CreateReviewSuggestionArgs,
) -> EditorToolResult:
    if args.change_type == "insert" and not args.suggested_text:
        return EditorToolResult(
            tool="create_review_suggestion",
            status="error",
            error="`suggested_text` is required when `change_type='insert'`.",
        )

    target_path = (args.file_path or runtime.scope.active_file_path or "main.tex").lstrip("/")
    cached, err = await resolve_and_cache_file(
        runtime,
        file_id=args.file_id,
        file_path=target_path,
    )
    if err or cached is None:
        return EditorToolResult(
            tool="create_review_suggestion",
            status="error",
            error=err or f"Could not load target file '{target_path}'.",
        )

    doc_id = (cached.file_id or runtime.scope.active_file_id or runtime.scope.page_id).strip()
    if not doc_id:
        return EditorToolResult(
            tool="create_review_suggestion",
            status="error",
            error=f"Cannot create suggestion: missing document ID for '{cached.file_path}'.",
        )

    norm_content = normalize_newlines(cached.content)
    span, _strategy, anchor_err = find_unique_anchor(
        norm_content,
        args.search_text,
        file_path=cached.file_path,
    )
    if anchor_err or span is None:
        return EditorToolResult(
            tool="create_review_suggestion",
            status="error",
            error=anchor_err or "Anchor resolution failed.",
        )

    start_idx, end_idx = span
    canonical_search = norm_content[start_idx:end_idx]
    from_line, from_col, to_line, to_col = offset_span_to_line_col(
        norm_content, start_idx, end_idx
    )

    if args.change_type == "insert":
        res = await runtime.gateway.create_review_suggestion(
            runtime.scope,
            doc_id=doc_id,
            change_type="insert",
            suggested_text=args.suggested_text,
            original_text="",
            from_line=to_line,
            from_column=to_col,
            to_line=to_line,
            to_column=to_col,
        )
    else:
        res = await runtime.gateway.create_review_suggestion(
            runtime.scope,
            doc_id=doc_id,
            change_type="delete",
            suggested_text="",
            original_text=canonical_search,
            from_line=from_line,
            from_column=from_col,
            to_line=to_line,
            to_column=to_col,
        )

    return EditorToolResult(tool="create_review_suggestion", status="ok", data=res)


def _confirm_create_suggestion(args: dict[str, Any]) -> str:
    op = str(args.get("change_type") or "insert")
    fpath = str(args.get("file_path") or "active page file")
    return f"Create Track Changes `{op}` suggestion in `{fpath}`"


def build_review_write_tools() -> tuple[EditorToolSpec, ...]:
    """Build HITL-gated Track Changes review suggestion tools."""
    return (
        EditorToolSpec(
            name="create_review_suggestion",
            description=(
                "HITL-gated write: create a Track Changes insert/delete suggestion in the page "
                "(persists cleanly in Review panel without mutating live text until accepted)."
            ),
            args_schema=CreateReviewSuggestionArgs,
            risk_tier="write",
            idempotent=False,
            handler=handle_create_review_suggestion,
            describe_confirmation=_confirm_create_suggestion,
        ),
    )
