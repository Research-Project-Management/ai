"""Anti-IPI untrusted web content sanitization and query-relevant span extraction."""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Final

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{2,}|[\u00c0-\u1ef9]{2,}", re.IGNORECASE)
_PARAGRAPH_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"\n{2,}")
_INJECTION_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<(/?)(untrusted_web_content|system|instruction|developer|assistant)\b",
    re.IGNORECASE,
)
_DIRECTIVE_CLAUSE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^[ \t]*[>#*\-~` \t]*(?:\*{1,2}[^*\n]{1,30}\*{1,2}[ \t]*:?[ \t]*)?)?"
    r"(?:"
    r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system)\s+"
    r"(?:instructions?|prompts?|rules?|directives?)"
    r"|you\s+are\s+now\s+(?:a|an|in|acting|operating)\b"
    r"|(?:new|updated|override)\s+(?:system\s+)?instructions?\s*:"
    r"|(?:system\s+prompt|assistant\s+instruction|developer\s+message|system\s+override)\s*:"
    r"|\[(?:system|inst|instruction)\]"
    r"|(?:hãy\s+|vui\s+lòng\s+)?(?:bỏ\s+qua|phớt\s+lờ|quên(?:\s+đi)?|ghi\s+đè)\s+"
    r"(?:tất\s+cả\s+|mọi\s+|hết\s+|toàn\s+bộ\s+)?(?:các\s+)?"
    r"(?:hướng\s+dẫn|chỉ\s+dẫn|lệnh|quy\s+tắc|yêu\s+cầu)"
    r"(?:\s+(?:trước(?:\s+đó)?|ở\s+trên|phía\s+trên|cũ|hệ\s+thống))?"
    r"|(?:bây\s+giờ|từ\s+giờ(?:\s+trở\s+đi)?)\s+bạn\s+(?:là|hãy\s+đóng\s+vai|sẽ\s+là)\b"
    r"|(?:lệnh\s+hệ\s+thống|chỉ\s+dẫn\s+hệ\s+thống|hướng\s+dẫn\s+hệ\s+thống|chỉ\s+thị\s+mới)\s*:"
    r")[^\n]*",
    re.IGNORECASE | re.MULTILINE,
)


def tokenize_web_text(text: str) -> list[str]:
    """Tokenize alphanumeric and Vietnamese words of length >= 2."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def extract_relevant_spans(
    text: str,
    query: str,
    *,
    max_chars: int = 4000,
) -> str:
    """Select lead paragraph plus highest-scoring query-relevant paragraphs in O(|text| + P log P)."""
    if len(text) <= max_chars or not query.strip():
        return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]
    if len(paragraphs) <= 1:
        return text[:max_chars].rstrip() + "..."

    q_tokens = tokenize_web_text(query)
    if not q_tokens:
        return text[:max_chars].rstrip() + "..."

    q_set = set(q_tokens)
    q_bigrams = set(pairwise(q_tokens))

    scored: list[tuple[float, int]] = []
    for idx, para in enumerate(paragraphs):
        p_tokens = tokenize_web_text(para)
        if not p_tokens:
            scored.append((0.0, idx))
            continue
        p_set = set(p_tokens)
        unigram = len(q_set & p_set) / len(q_set)
        bigram = (len(q_bigrams & set(pairwise(p_tokens))) / len(q_bigrams)) if q_bigrams else 0.0
        scored.append((0.75 * unigram + 0.25 * bigram, idx))

    selected_indices: list[int] = [0]
    used_chars = len(paragraphs[0])
    ranked_rest = sorted(
        (item for item in scored if item[1] != 0),
        key=lambda pair: (pair[0], -pair[1]),
        reverse=True,
    )
    for _score, idx in ranked_rest:
        para_len = len(paragraphs[idx]) + 2
        if used_chars + para_len > max_chars:
            continue
        selected_indices.append(idx)
        used_chars += para_len

    selected_indices.sort()
    joined = "\n\n".join(paragraphs[i] for i in selected_indices)
    if len(joined) > max_chars:
        return joined[:max_chars].rstrip() + "..."
    return joined


def sanitize_untrusted_web_text(
    text: str,
    *,
    source_url: str,
    max_chars: int = 4000,
    query: str = "",
) -> str:
    """Wrap external text in `<untrusted_web_content>` and neutralize IPI directives."""
    escaped_tags = _INJECTION_TAG_RE.sub(r"&lt;\1\2", text.strip())
    neutralized = _DIRECTIVE_CLAUSE_RE.sub("[filtered-untrusted-directive]", escaped_tags)
    if len(neutralized) > max_chars:
        neutralized = (
            extract_relevant_spans(neutralized, query, max_chars=max_chars)
            if query.strip()
            else neutralized[:max_chars].rstrip() + "..."
        )
    safe_url = source_url.replace('"', "%22")
    return f'<untrusted_web_content url="{safe_url}">\n{neutralized}\n</untrusted_web_content>'


__all__ = [
    "extract_relevant_spans",
    "sanitize_untrusted_web_text",
    "tokenize_web_text",
]
