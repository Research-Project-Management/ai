"""Render bounded handoff projections at the prompt seam."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ai.orchestrator.handoff.build import _clip, build_entries
from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.agents.result import AgentResult


def render_round(
    entries: Sequence[BlackboardEntry],
    *,
    target_is_air_gapped: bool = False,
    include_prose: bool = True,
    max_chars: int = 3600,
) -> str:
    """Render visible round records into one bounded prompt block."""
    if not entries or max_chars <= 0:
        return ""
    visible = [entry for entry in entries if not target_is_air_gapped or entry.visibility == "public_safe"]
    if not visible:
        return ""

    sections = ["[Prior Round Handoff]"]
    provenance: list[str] = []
    unresolved: list[str] = []
    prose: list[BlackboardEntry] = []
    for entry in visible:
        for key, values in entry.verified_ids.items():
            for value in values:
                if len(provenance) < 16:
                    provenance.append(f"{key}={value} | agent={entry.producer}")
        for question in entry.unresolved_questions:
            if len(unresolved) < 4:
                unresolved.append(f"[{entry.producer}] {question}")
        if entry.summary and not entry.summary.startswith("[ERROR]"):
            prose.append(entry)

    if provenance:
        sections.append("[Verified Entities]\n" + "\n".join(f"- {row}" for row in provenance))
    if unresolved:
        sections.append("Unresolved Questions (ask user via ask_user_question): " + "; ".join(unresolved))
    if include_prose and prose:
        used = sum(len(section) + 1 for section in sections)
        remaining = max_chars - used - 24
        if remaining >= 80:
            per_entry = max(80, remaining // len(prose))
            for entry in prose:
                prefix = f"- [{entry.producer}]: "
                sections.append(prefix + _clip(entry.summary, max(40, per_entry - len(prefix))))

    if len(sections) == 1:
        return ""
    rendered = "\n".join(sections)
    return _clip(rendered, max_chars) if len(rendered) > max_chars else rendered


def render_ledger(
    ledger: Sequence[Mapping[str, object]],
    *,
    target_is_air_gapped: bool = False,
    max_chars: int = 1600,
) -> str:
    """Render bounded verified entities from a previous turn."""
    if not ledger or max_chars <= 0:
        return ""
    visible = [
        item for item in ledger
        if not target_is_air_gapped or item.get("visibility") == "public_safe"
    ]
    ids: list[str] = []
    seen: set[str] = set()
    assets: list[str] = []
    for item in reversed(visible):
        producer = str(item.get("producer") or "agent")
        raw_ids = item.get("verified_ids")
        if isinstance(raw_ids, Mapping):
            for key, values in raw_ids.items():
                if isinstance(values, list | tuple):
                    for value in values[:4]:
                        row = f"{key}={value} | agent={producer}"
                        if row not in seen and len(ids) < 12:
                            seen.add(row)
                            ids.append(row)
        raw_assets = item.get("exported_assets")
        if not target_is_air_gapped and isinstance(raw_assets, list | tuple):
            for asset in raw_assets[:2]:
                if not isinstance(asset, Mapping) or len(assets) >= 2:
                    continue
                kind = str(asset.get("kind") or "asset")
                payload = asset.get("payload")
                snippet = (
                    str(payload.get("latex") or payload.get("content") or "").strip()
                    if isinstance(payload, Mapping)
                    else ""
                )
                if snippet:
                    assets.append(f"[{kind} from {producer}]\n{_clip(snippet, 650)}")
    if not ids and not assets:
        return ""
    sections = ["[Prior Turn Entity Ledger]"]
    if ids:
        sections.append("\n".join(f"- {row}" for row in ids))
    if assets:
        sections.append("\n".join(assets))
    rendered = "\n".join(sections)
    return _clip(rendered, max_chars) if len(rendered) > max_chars else rendered


def build_structured_handoff(
    outputs: Sequence[AgentResult],
    *,
    max_chars: int = 3000,
    include_prose: bool = True,
) -> str:
    """Build a bounded prompt handoff directly from specialist results."""
    if not outputs or max_chars <= 0:
        return ""
    entries = build_entries(outputs, round_index=1)
    return render_round(entries, include_prose=include_prose, max_chars=max_chars)


__all__ = ["build_structured_handoff", "render_ledger", "render_round"]
