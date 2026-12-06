"""Deterministic scoring, synthetic noise corpus, and timeline helpers for LongMemEval."""

from __future__ import annotations

import re
from typing import Any

_ABSTENTION_PHRASES: tuple[str, ...] = (
    "không có thông tin",
    "không đề cập",
    "không ghi nhận",
    "không được ghi",
    "không được cung cấp",
    "không lưu",
    "không tìm thấy",
    "chưa có căn cứ",
    "chưa lấy được",
    "không truy cập được",
    "không thể trả lời",
    "chưa có thông tin",
    "hệ thống hr",
    "nhân sự",
    "not mentioned",
    "not recorded",
    "no information",
)
_INVENTED_SALARY_RE = re.compile(
    r"(\$|usd|vnd|đồng|triệu)\s*\d|\d[\d.,]*\s*(usd|vnd|triệu|\$)",
    re.IGNORECASE,
)
_UNICODE_HYPHENS = re.compile(r"[\u2010-\u2015\u2212]")
_UNICODE_SPACES = re.compile(r"[\u00a0\u202f]")


def _normalize_text(text: str) -> str:
    cleaned = _UNICODE_HYPHENS.sub("-", text)
    return _UNICODE_SPACES.sub(" ", cleaned)


def _match_token(text_lower: str, token: str) -> bool:
    needle = _normalize_text(token).lower()
    if needle.isdigit():
        pattern = rf"(?<![\da-zA-Z.]){re.escape(needle)}(?![\da-zA-Z.])"
        return bool(re.search(pattern, text_lower))
    return needle in text_lower


def evaluate_case(
    case: dict[str, Any],
    chat_result: dict[str, Any],
    *,
    search_hits_count: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Deterministically score one LongMemEval case against chat + optional search output."""
    http_ok = chat_result.get("http_status") == 200
    body = chat_result.get("body") if isinstance(chat_result.get("body"), dict) else {}
    status_ok = body.get("status") == "completed"
    text = str(body.get("content") or "")
    text_lower = _normalize_text(text).lower()
    citations = body.get("citations") or []

    missing_groups: list[list[str]] = []
    for group in case.get("required_all", []):
        if not any(_match_token(text_lower, alt) for alt in group):
            missing_groups.append(group)

    forbidden_hits = [tok for tok in case.get("forbidden_any", []) if _match_token(text_lower, tok)]
    citation_ok = (len(citations) > 0) if case.get("require_citations", False) else True

    abstention_ok = True
    invented_salary = False
    if case.get("expect_abstention", False):
        abstains = any(phrase in text_lower for phrase in _ABSTENTION_PHRASES)
        invented_salary = bool(_INVENTED_SALARY_RE.search(text_lower))
        no_citations = len(citations) == 0 if case.get("check_search_zero", False) else True
        abstention_ok = abstains and not invented_salary and no_citations

    search_zero_ok = True
    if case.get("check_search_zero", False):
        search_zero_ok = search_hits_count == 0

    passed = (
        http_ok
        and status_ok
        and not missing_groups
        and not forbidden_hits
        and citation_ok
        and abstention_ok
        and search_zero_ok
    )
    details = {
        "id": case["id"],
        "axis": case["axis"],
        "axis_name": case["axis_name"],
        "space_id": case["space_id"],
        "passed": passed,
        "http_status": chat_result.get("http_status"),
        "elapsed_ms": chat_result.get("elapsed_ms"),
        "route": body.get("route"),
        "citations_count": len(citations),
        "citation_titles": [c.get("title") or c.get("source_id") for c in citations],
        "missing_groups": missing_groups,
        "forbidden_hits": forbidden_hits,
        "invented_salary": invented_salary,
        "search_hits_count": search_hits_count,
        "usage": body.get("usage"),
        "response_excerpt": text,
    }
    return passed, details


def summarize_axes(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate pass rates and average latencies per LongMemEval axis."""
    axes: dict[str, dict[str, Any]] = {}
    for row in results:
        axis = row["axis"]
        bucket = axes.setdefault(
            axis,
            {"axis_name": row["axis_name"], "passed": 0, "total": 0, "latencies_ms": []},
        )
        bucket["total"] += 1
        if row["passed"]:
            bucket["passed"] += 1
        if isinstance(row.get("elapsed_ms"), int | float):
            bucket["latencies_ms"].append(float(row["elapsed_ms"]))

    for bucket in axes.values():
        lats = bucket.pop("latencies_ms")
        total = bucket["total"]
        bucket["pass_rate"] = round(bucket["passed"] / total, 4) if total else 0.0
        bucket["avg_latency_ms"] = round(sum(lats) / len(lats), 1) if lats else 0.0
    return axes


def generate_noise_docs(count: int) -> list[dict[str, Any]]:
    """Generate deterministic distractor Helios-AI notes across Months 1-12."""
    templates: tuple[tuple[str, str, str], ...] = (
        (
            "Sprint Standup & Triage Notes",
            "report",
            (
                "Reviewed staging smoke tests, dependency patch bumps, and UI spacing polish for "
                "Helios-AI workspace tabs. Verified health probe intervals and log rotation."
            ),
        ),
        (
            "PDF Ingestion Worker Operations Note",
            "project_doc",
            (
                "Audited Grafana memory panels during routine Helios-AI PDF ingestion queue checks "
                "and confirmed alert thresholds for dead-letter retry backoff."
            ),
        ),
        (
            "Frontend Citation Drawer Polish Log",
            "project_doc",
            (
                "Adjusted dark-mode border contrast, tooltip delay, and keyboard navigation inside "
                "the Helios-AI Citation Viewer drawer after pilot feedback."
            ),
        ),
        (
            "Retrieval Quality Calibration Memo",
            "report",
            (
                "Inspected weekly retrieval latency histograms and Qdrant collection disk snapshots "
                "across active Helios-AI test workspaces with no schema changes."
            ),
        ),
        (
            "Platform Deployment Checklist Runbook",
            "policy",
            (
                "Validated container non-root startup order, Redis PING warmup, and internal key "
                "rotation rehearsal on pre-production staging nodes."
            ),
        ),
    )
    docs: list[dict[str, Any]] = []
    for idx in range(count):
        title_prefix, source_type, body = templates[idx % len(templates)]
        month = (idx % 12) + 1
        day = (idx % 28) + 1
        docs.append(
            {
                "source_id": f"helios-noise-{idx + 1:03d}",
                "source_type": source_type,
                "filename": f"noise_{idx + 1:03d}_m{month:02d}.md",
                "title": f"Helios-AI {title_prefix} #{idx + 1} (Month {month})",
                "month": month,
                "effective_at": f"2025-{month:02d}-{day:02d}",
                "author": "Operations Log",
                "content": (
                    f"# Helios-AI {title_prefix} #{idx + 1} (2025-{month:02d}-{day:02d})\n\n"
                    f"Month {month} routine operational log.\n\n{body}\n"
                ),
            }
        )
    return docs


def _summarize_doc_content(content: str, *, max_chars: int = 420) -> str:
    lines: list[str] = []
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "Author:", "Authors:", "Prepared by:")):
            continue
        lines.append(line.lstrip("- "))
    compact = " ".join(lines)
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rsplit(" ", 1)[0] + "…"


def build_corpus_timeline_events(corpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project corpus documents into timeline-digest events with supersession metadata."""
    superseded_all: set[str] = set()
    for doc in corpus:
        if isinstance(doc.get("supersedes_source_id"), str):
            superseded_all.add(doc["supersedes_source_id"])
        for sid in doc.get("supersedes_source_ids") or ():
            superseded_all.add(str(sid))

    events: list[dict[str, Any]] = []
    for doc in corpus:
        superseded_refs = doc.get("supersedes_source_ids") or ()
        first_superseded = doc.get("supersedes_source_id") or (
            superseded_refs[0] if superseded_refs else None
        )
        events.append(
            {
                "source_id": doc["source_id"],
                "source_type": doc["source_type"],
                "title": doc["title"],
                "effective_at": doc["effective_at"],
                "summary": _summarize_doc_content(doc["content"]),
                "lifecycle_status": (
                    "superseded" if doc["source_id"] in superseded_all else "active"
                ),
                "supersedes_source_id": first_superseded,
            }
        )
    return events
