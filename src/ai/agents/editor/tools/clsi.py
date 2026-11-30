"""CLSI LaTeX compilation verification (Error Assist) and TeXcount word-count tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.editor.gateway.contracts import EditorCompileResult, EditorWordCount
from ai.agents.editor.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)


class CompilePageArgs(BaseModel):
    main_file: str | None = Field(
        default=None,
        description="Optional main .tex entry path (defaults to project main file, e.g. main.tex).",
    )
    source: str | None = Field(
        default=None,
        description=(
            "Optional candidate LaTeX source to verify in-memory without modifying saved files. "
            "Omit to compile the current saved workspace files."
        ),
    )
    syntax_only: bool = Field(
        default=True,
        description="Use fast -draftmode syntax/compile check (no PDF output) for rapid verification.",
    )
    engine: Literal["pdflatex", "xelatex", "lualatex", "latex"] | None = Field(
        default=None,
        description="Optional TeX engine override.",
    )


class WordCountArgs(BaseModel):
    main_file: str | None = Field(
        default=None,
        description="Optional main .tex entry path to count words for.",
    )


async def handle_compile_page(
    runtime: EditorToolRuntime,
    args: CompilePageArgs,
) -> EditorToolResult:
    compile_fn: Any = getattr(runtime.gateway, "compile_page", None)
    if compile_fn is None:
        return EditorToolResult(
            tool="compile_page",
            status="error",
            error="CLSI compilation is not available in the active editor gateway.",
        )

    result: EditorCompileResult = await compile_fn(
        runtime.scope,
        main_file=args.main_file,
        source=args.source,
        syntax_only=args.syntax_only,
        engine=args.engine,
    )
    return EditorToolResult(
        tool="compile_page",
        status="ok",
        data={
            "success": result.success,
            "status": result.status,
            "outcome": result.outcome,
            "error": result.error,
            "duration_ms": result.duration_ms,
            "timed_out": result.timed_out,
            "error_count": result.error_count,
            "warning_count": result.warning_count,
            "diagnostics": [
                {
                    "severity": d.severity,
                    "file": d.file,
                    "line": d.line,
                    "message": d.message,
                }
                for d in result.diagnostics
            ],
            "log_excerpt": result.log_excerpt if not result.success else "",
        },
    )


async def handle_word_count(
    runtime: EditorToolRuntime,
    args: WordCountArgs,
) -> EditorToolResult:
    wc_fn: Any = getattr(runtime.gateway, "get_word_count", None)
    if wc_fn is None:
        return EditorToolResult(
            tool="get_word_count",
            status="error",
            error="CLSI word count is not available in the active editor gateway.",
        )

    counts: EditorWordCount = await wc_fn(runtime.scope, main_file=args.main_file)
    return EditorToolResult(
        tool="get_word_count",
        status="ok",
        data={
            "total_words": counts.total_words,
            "text_words": counts.text_words,
            "header_words": counts.header_words,
            "caption_words": counts.caption_words,
            "math_inline": counts.math_inline,
            "math_display": counts.math_display,
        },
    )


def build_clsi_tools() -> tuple[EditorToolSpec, ...]:
    """Build read-only CLSI compilation diagnosis and TeXcount word-count tools."""
    return (
        EditorToolSpec(
            name="compile_page",
            description=(
                "Compile the LaTeX document via CLSI (defaults to fast syntax_only mode) and return "
                "structured compiler diagnostics (file, line, severity, message). Use when debugging "
                "real LaTeX compilation errors or verifying a proposed fix."
            ),
            args_schema=CompilePageArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_compile_page,
        ),
        EditorToolSpec(
            name="get_word_count",
            description=(
                "Calculate accurate LaTeX word counts (text, headers, captions, math) via CLSI TeXcount."
            ),
            args_schema=WordCountArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_word_count,
        ),
    )
