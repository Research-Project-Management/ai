"""Backend payload -> Editor citations, review threads, CLSI compile, and word count projections."""

from __future__ import annotations

from typing import Any

from ai.agents.editor.adapters.gateway.contracts import (
    EditorCitationEntry,
    EditorCompileDiagnostic,
    EditorCompileResult,
    EditorReviewComment,
    EditorReviewSuggestion,
    EditorWordCount,
)


def extract_author_name(item: dict[str, Any]) -> str:
    """Extract display author name from nested or flat comment/suggestion payloads."""
    author_obj = item.get("author")
    if isinstance(author_obj, dict):
        return str(author_obj.get("name") or "").strip()
    return str(item.get("authorName") or item.get("author") or "").strip()


def project_citation_entries(raw: Any, *, limit: int) -> list[EditorCitationEntry]:
    """Map `/spaces/{space_id}/citations` JSON payloads into EditorCitationEntry DTOs."""
    raw_list = raw.get("entries") or raw.get("items") or [] if isinstance(raw, dict) else raw
    if not isinstance(raw_list, list):
        return []

    capped = max(1, min(limit, 500))
    entries: list[EditorCitationEntry] = []
    for item in raw_list[:capped]:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or item.get("citeKey") or "").strip()
        if not key:
            continue
        raw_authors = item.get("authors") if item.get("authors") is not None else item.get("author")
        if isinstance(raw_authors, list):
            authors = ", ".join(str(a).strip() for a in raw_authors if str(a).strip())
        else:
            authors = str(raw_authors or "").strip()
        raw_file = item.get("file") or item.get("sourceFile") or item.get("filePath") or ""
        entries.append(
            EditorCitationEntry(
                key=key,
                entry_type=str(item.get("entryType") or item.get("type") or ""),
                title=str(item.get("title") or "").strip(),
                authors=authors,
                year=str(item.get("year") or "").strip(),
                file_path=str(raw_file).lstrip("/"),
                raw=str(item.get("raw") or item.get("rawBibtex") or "").strip()[:1200],
            )
        )
    return entries


def project_review_comments(raw: Any, *, limit: int = 80) -> list[EditorReviewComment]:
    """Map `/comments` JSON payload into EditorReviewComment DTOs."""
    entries = raw.get("comments", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []

    comments: list[EditorReviewComment] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        raw_replies = item.get("replies")
        replies = (
            tuple(r for r in raw_replies if isinstance(r, dict))
            if isinstance(raw_replies, list)
            else ()
        )
        comments.append(
            EditorReviewComment(
                id=str(item.get("id") or ""),
                status=str(item.get("status") or ("resolved" if item.get("resolved") else "open")),
                author=extract_author_name(item),
                content=str(item.get("content") or item.get("text") or "").strip()[:1000],
                line=int(item["line"]) if isinstance(item.get("line"), int) else None,
                line_end=int(item["lineEnd"]) if isinstance(item.get("lineEnd"), int) else None,
                replies=replies[:10],
            )
        )
    return comments


def project_review_suggestions(raw: Any, *, limit: int = 80) -> list[EditorReviewSuggestion]:
    """Map `/suggestions` JSON payload into EditorReviewSuggestion DTOs."""
    entries = raw.get("suggestions", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []

    suggestions: list[EditorReviewSuggestion] = []
    for item in entries[:limit]:
        if not isinstance(item, dict):
            continue
        suggestions.append(
            EditorReviewSuggestion(
                id=str(item.get("id") or ""),
                status=str(item.get("status") or "pending"),
                change_type=str(item.get("type") or item.get("changeType") or "insert"),
                author=extract_author_name(item),
                original_text=str(item.get("originalText") or ""),
                suggested_text=str(item.get("suggestedText") or item.get("text") or ""),
                from_line=int(item["fromLine"]) if isinstance(item.get("fromLine"), int) else None,
                to_line=int(item["toLine"]) if isinstance(item.get("toLine"), int) else None,
            )
        )
    return suggestions


def project_compile_result(raw: Any) -> EditorCompileResult:
    """Map `/api/v1/pages/clsi/compile` JSON into a compact, LLM-safe EditorCompileResult."""
    if not isinstance(raw, dict):
        return EditorCompileResult(success=False, status="failure", error="Invalid CLSI response")

    raw_diags = raw.get("diagnostics")
    diagnostics: list[EditorCompileDiagnostic] = []
    if isinstance(raw_diags, list):
        for item in raw_diags:
            if not isinstance(item, dict):
                continue
            msg = str(item.get("message") or item.get("text") or "").strip()
            if not msg:
                continue
            raw_line = item.get("line")
            line_num = int(raw_line) if isinstance(raw_line, int) and raw_line > 0 else None
            diagnostics.append(
                EditorCompileDiagnostic(
                    severity=str(item.get("severity") or item.get("level") or "error").lower(),
                    message=msg[:300],
                    file=str(item.get("file") or item.get("filePath") or "").lstrip("/"),
                    line=line_num,
                )
            )

    diagnostics.sort(key=lambda d: (0 if d.severity == "error" else 1, d.line or 10**9))
    raw_summary = raw.get("diagnosticsSummary")
    summary: dict[str, Any] = raw_summary if isinstance(raw_summary, dict) else {}
    error_count = (
        int(summary["errorCount"])
        if isinstance(summary.get("errorCount"), int)
        else sum(1 for d in diagnostics if d.severity == "error")
    )
    warning_count = (
        int(summary["warningCount"])
        if isinstance(summary.get("warningCount"), int)
        else sum(1 for d in diagnostics if d.severity != "error")
    )
    logs_text = str(raw.get("logs") or "").strip()
    log_excerpt = logs_text[-1500:] if len(logs_text) > 1500 else logs_text
    raw_dur = raw.get("durationMs")
    return EditorCompileResult(
        success=bool(raw.get("success")),
        status=str(raw.get("status") or ("success" if raw.get("success") else "failure")),
        outcome=str(raw.get("outcome") or ""),
        error=str(raw.get("error") or "").strip()[:400],
        duration_ms=int(raw_dur) if isinstance(raw_dur, (int, float)) else 0,
        timed_out=bool(raw.get("timedOut")),
        error_count=error_count,
        warning_count=warning_count,
        diagnostics=tuple(diagnostics[:30]),
        log_excerpt=log_excerpt,
    )


def project_word_count(raw: Any) -> EditorWordCount:
    """Map `/api/v1/pages/clsi/word-count` JSON into EditorWordCount."""
    if not isinstance(raw, dict):
        return EditorWordCount()
    raw_counts = raw.get("counts")
    counts: dict[str, Any] = raw_counts if isinstance(raw_counts, dict) else raw

    def _int(keys: tuple[str, ...]) -> int:
        for k in keys:
            val = counts.get(k)
            if isinstance(val, (int, float)):
                return int(val)
        return 0

    text_words = _int(("words", "text", "textWords", "wordsInText"))
    header_words = _int(("headers", "headerWords", "wordsInHeaders"))
    caption_words = _int(("captions", "captionWords", "wordsOutsideText", "other"))
    total = _int(("total", "totalWords")) or (text_words + header_words + caption_words)
    return EditorWordCount(
        total_words=total,
        text_words=text_words,
        header_words=header_words,
        caption_words=caption_words,
        math_inline=_int(("mathInline", "inlineMath")),
        math_display=_int(("mathDisplay", "displayMath")),
    )


__all__ = [
    "extract_author_name",
    "project_citation_entries",
    "project_compile_result",
    "project_review_comments",
    "project_review_suggestions",
    "project_word_count",
]
