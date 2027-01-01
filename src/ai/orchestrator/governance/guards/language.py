"""Deterministic language-consistency guard for user-facing drafts."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.resolve import latest_user_query
from ai.shared.contracts.output import DraftOutput

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_VIETNAMESE_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặ]")
_LATIN_RE = re.compile(r"[A-Za-zÀ-ỹ]")
_TRANSLATION_RE = re.compile(
    r"\b(?:dịch\s+sang|translate\s+(?:to|into)|in\s+(?:english|vietnamese|chinese|japanese))\b",
    re.IGNORECASE,
)


def _language(text: str) -> str:
    """Return a conservative language-family hint; short technical text is unknown."""
    if not text.strip():
        return "unknown"
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    vietnamese = len(_VIETNAMESE_RE.findall(text))
    if cjk >= 2 and cjk >= latin:
        return "zh"
    # A single Vietnamese diacritic is enough to distinguish common short
    # requests such as ``Xóa bài`` from generic Latin/English text. Requiring
    # two marks misclassified short user commands and triggered a destructive
    # language-retry loop.
    if vietnamese >= 1:
        return "vi"
    if latin >= 3:
        return "latin"
    return "unknown"


class LanguageIntegrityGuard:
    """Detect a draft that visibly switched away from the user's language."""

    supports_live_streaming: bool = False

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput:
        del config
        query = latest_user_query(state.get("messages") or ())
        expected = _language(query)
        observed = _language(draft.content)
        mismatch = expected != "unknown" and observed not in {"unknown", expected, "latin"}
        if expected == "latin" and observed == "vi":
            mismatch = True
        # An explicit translation target is a deliberate language switch, not
        # a violation of the normal same-language response contract.
        if _TRANSLATION_RE.search(query):
            mismatch = False
        validation = {"expected": expected, "observed": observed, "passed": not mismatch}
        return draft.model_copy(
            update={"artifacts": {**draft.artifacts, "language_validation": validation}}
        )


__all__ = ["LanguageIntegrityGuard"]
