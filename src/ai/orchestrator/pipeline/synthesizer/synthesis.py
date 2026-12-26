"""Synthesizer prompt builder and O(N) global citation deduplication."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from ai.orchestrator.prompting.synthesis_prompt import build_synthesis_prompt
from ai.shared.citations.markers import (
    CITATION_INSTRUCTIONS,
    format_evidence_tag,
    remap_citation_markers,
)
from ai.shared.contracts.agents.registry import AgentName
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.text import prune_head_tail

_SYNTHESIS_MAX_CHARS_PER_SPECIALIST = 12_000
_ADDITIVE_COUNTER_KEYS = frozenset({"steps", "tool_calls_executed"})
_LIST_CONCAT_KEYS = frozenset(
    {
        "widgets",
        "editor_patches",
        "exported_assets",
        "provenance",
        "blocked_sources",
        "unresolved_questions",
    }
)
_GROUNDING_STATUSES = frozenset({"grounded", "partial", "unsupported", "not_assessed"})


def _artifact_key(value: Any) -> tuple[str, str, Any] | None:
    """Build an average-O(1) dedupe key for hashable or JSON-shaped artifacts."""
    try:
        hash(value)
    except TypeError:
        try:
            serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            # Preserve equality-based deduplication for artifacts outside the JSON contract.
            return None
        return ("json", type(value).__qualname__, serialized)
    return ("hash", type(value).__qualname__, value)


def merge_specialist_artifacts(outputs: Sequence[AgentResult]) -> dict[str, Any]:
    """Merge agent result artifacts without list overwrites or stale evidence flags."""
    if not outputs:
        return {}
    merged: dict[str, Any] = {}
    counters: dict[str, int] = {}
    concat_lists: dict[str, list[Any]] = {}
    concat_seen: dict[str, set[tuple[str, str, Any]]] = {}
    verified_entities: dict[str, list[str]] = {}
    verified_entity_seen: dict[str, set[str]] = {}
    grounding_statuses: list[str] = []

    for out in outputs:
        for key, value in out.artifacts.items():
            if key in {"low_evidence", "abstained"}:
                continue
            if key == "grounding_status" and value in _GROUNDING_STATUSES:
                grounding_statuses.append(str(value))
            elif key in _ADDITIVE_COUNTER_KEYS and isinstance(value, int):
                counters[key] = counters.get(key, 0) + value
            elif key in _LIST_CONCAT_KEYS and isinstance(value, list | tuple):
                bucket = concat_lists.setdefault(key, [])
                seen = concat_seen.setdefault(key, set())
                for item in value:
                    item_key = _artifact_key(item)
                    if item_key is None:
                        if item not in bucket:
                            bucket.append(item)
                    elif item_key not in seen:
                        seen.add(item_key)
                        bucket.append(item)
            elif key == "verified_entities" and isinstance(value, Mapping):
                for id_key, raw_ids in value.items():
                    if isinstance(raw_ids, list | tuple):
                        normalized_key = str(id_key)
                        target = verified_entities.setdefault(normalized_key, [])
                        seen_ids = verified_entity_seen.setdefault(normalized_key, set())
                        for rid in raw_ids:
                            s_rid = str(rid).strip()
                            if s_rid and s_rid not in seen_ids:
                                seen_ids.add(s_rid)
                                target.append(s_rid)
            else:
                merged[key] = value

    for k, v in counters.items():
        merged[k] = v
    for k, items in concat_lists.items():
        if items:
            merged[k] = items
    if verified_entities:
        merged["verified_entities"] = verified_entities
    if grounding_statuses:
        if "not_assessed" in grounding_statuses:
            merged["grounding_status"] = "not_assessed"
        elif all(status == "grounded" for status in grounding_statuses):
            merged["grounding_status"] = "grounded"
        elif all(status == "unsupported" for status in grounding_statuses):
            merged["grounding_status"] = "unsupported"
        else:
            merged["grounding_status"] = "partial"

    ok_outputs = [
        o for o in outputs if o.status == "ok" and not bool(o.artifacts.get("all_tools_failed"))
    ]
    failed_outputs = [
        o for o in outputs if o.status == "error" or bool(o.artifacts.get("all_tools_failed"))
    ]

    has_abstain_signal = any("abstained" in o.artifacts for o in outputs)
    has_evidence_signal = any(
        "low_evidence" in o.artifacts or "abstained" in o.artifacts for o in outputs
    )
    has_grounded_answer = any(
        bool(o.citations) and not bool(o.artifacts.get("abstained")) for o in ok_outputs
    )
    if has_abstain_signal:
        merged["abstained"] = bool(ok_outputs) and all(
            bool(o.artifacts.get("abstained")) for o in ok_outputs
        )
    if has_evidence_signal:
        if has_grounded_answer:
            merged["low_evidence"] = False
        else:
            ev_candidates = [
                o for o in outputs if "low_evidence" in o.artifacts or "abstained" in o.artifacts
            ]
            merged["low_evidence"] = bool(ev_candidates) and all(
                bool(o.artifacts.get("low_evidence") or o.artifacts.get("abstained"))
                for o in ev_candidates
            )

    if failed_outputs and ok_outputs:
        merged["transaction_status"] = {
            "partial_failure": True,
            "succeeded_agents": [o.agent for o in ok_outputs],
            "failed_agents": [o.agent for o in failed_outputs],
        }
    return merged


def prepare_synthesis_bundle(
    outputs: Sequence[AgentResult],
    *,
    max_per_specialist_chars: int = _SYNTHESIS_MAX_CHARS_PER_SPECIALIST,
) -> tuple[str, list[CitationItem]]:
    """Build Synthesizer prompt + O(N)-deduplicated global citations with aligned indices."""
    sections: list[str] = []
    global_citations: list[CitationItem] = []
    dedupe_index: dict[tuple[str, str | None, int | None, str | None, str], int] = {}

    for out in outputs:
        if out.status == "error":
            sections.append(
                f"### Specialist: {out.agent} [ERROR]\nError: "
                f"{(out.error_detail.message if out.error_detail else out.error) or 'Unknown error'}"
            )
            continue

        local_to_global: dict[int, int] = {}
        citation_lines: list[str] = []
        for pos, cite in enumerate(out.citations, start=1):
            local_key = cite.index if cite.index is not None else pos
            dedupe_key = (
                cite.source_id.strip(),
                cite.evidence_id,
                cite.page,
                cite.locator,
                (cite.url or "").strip(),
            )
            existing_idx = dedupe_index.get(dedupe_key) if dedupe_key[0] else None
            if existing_idx is not None:
                assigned_idx = existing_idx
            else:
                assigned_idx = len(global_citations) + 1
                if dedupe_key[0]:
                    dedupe_index[dedupe_key] = assigned_idx
                global_citations.append(cite.model_copy(update={"index": assigned_idx}))

            local_to_global[local_key] = assigned_idx
            local_to_global.setdefault(pos, assigned_idx)

            parts = [f"{format_evidence_tag(assigned_idx)} (id={cite.source_id})"]
            if cite.title:
                parts.append(cite.title)
            if cite.page is not None:
                parts.append(f"(p. {cite.page})")
            if cite.url:
                parts.append(cite.url)
            if cite.snippet:
                preview = " ".join(cite.snippet.split())
                if len(preview) > 200:
                    preview = preview[:200] + "…"
                if preview:
                    parts.append(f'— "{preview}"')
            citation_lines.append(" ".join(parts))

        raw_body = out.content.strip()
        if raw_body and max_per_specialist_chars > 0 and len(raw_body) > max_per_specialist_chars:
            head = int(max_per_specialist_chars * 0.7)
            tail = max(500, max_per_specialist_chars - head)
            raw_body, _ = prune_head_tail(
                raw_body,
                threshold_chars=max_per_specialist_chars,
                head_chars=head,
                tail_chars=tail,
            )
        remapped_body = (
            remap_citation_markers(raw_body, local_to_global) if raw_body else "(empty output)"
        )
        header_tags: list[str] = ["OK"]
        if bool(out.artifacts.get("abstained")):
            header_tags.append("ABSTAINED")
        elif bool(out.artifacts.get("low_evidence")):
            header_tags.append("LOW_EVIDENCE")
        grounding = out.artifacts.get("grounding_status")
        if grounding in {"partial", "unsupported", "not_assessed"}:
            header_tags.append(f"GROUNDING_{str(grounding).upper()}")
        if citation_lines:
            header_tags.append(f"citations={len(citation_lines)}")
        header_label = f"{out.agent}[{out.task_id}]" if out.task_id else out.agent
        lines = [
            f"### Specialist: {header_label} [{' | '.join(header_tags)}]",
            remapped_body or "(empty output)",
        ]
        raw_entities = out.artifacts.get("verified_entities")
        if isinstance(raw_entities, Mapping) and raw_entities:
            ent_pairs = [
                f"{k}={','.join(str(x) for x in v[:3])}"
                for k, v in raw_entities.items()
                if isinstance(v, list | tuple) and v
            ]
            if ent_pairs:
                lines.append("Verified Entities: " + " | ".join(ent_pairs[:6]))
        if citation_lines:
            lines.append("Citations:\n" + "\n".join(citation_lines))
        sections.append("\n".join(lines))

    findings = "\n\n---\n\n".join(sections) if sections else "(no specialist findings)"
    citation_rule = (
        CITATION_INSTRUCTIONS
        if global_citations
        else (
            "No numbered citations are available in this turn—do NOT emit any `[[cite:...]]` "
            "or `[cite:...]` markers anywhere in your response."
        )
    )
    internal_names = ", ".join(f"`{agent.value}`" for agent in AgentName)
    prompt = build_synthesis_prompt(
        findings=findings,
        citation_rule=citation_rule,
        internal_names=internal_names,
    )
    return prompt, global_citations


def find_output_conflicts(outputs: Sequence[AgentResult]) -> tuple[dict[str, object], ...]:
    """Return task-level disagreements without asking an LLM to judge them."""
    grouped: dict[str, list[AgentResult]] = defaultdict(list)
    for output in outputs:
        if output.task_id:
            grouped[output.task_id].append(output)

    conflicts: list[dict[str, object]] = []
    for task_id, task_outputs in grouped.items():
        signatures = {
            (output.status, " ".join(output.content.split()).lower()) for output in task_outputs
        }
        if len(signatures) <= 1:
            continue
        conflicts.append(
            {
                "task_id": task_id,
                "agents": [output.agent for output in task_outputs],
                "statuses": [output.status for output in task_outputs],
            }
        )
    return tuple(conflicts)


__all__ = ["find_output_conflicts", "merge_specialist_artifacts", "prepare_synthesis_bundle"]
