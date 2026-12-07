"""Structured Handoff Blackboard extracting & projecting cross-agent state."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from ai.shared.contracts.agent_spec import AgentOutput
from ai.shared.contracts.harness import ArtifactVisibility, BlackboardEntry
from ai.shared.workflow.spill import prune_head_tail

_ID_KEYS = frozenset(
    {
        "id",
        "item_id",
        "page_id",
        "work_item_id",
        "project_id",
        "experiment_id",
        "run_id",
        "sweep_id",
        "artifact_id",
        "protocol_id",
        "capsule_id",
        "document_id",
        "source_id",
        "file_id",
        "collection_id",
    }
)
_MAX_SUMMARY_CHARS = 3000
_MAX_QUESTION_CHARS = 220


def _clip(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    if limit >= 200:
        head = max(80, int((limit - 72) * 0.7))
        tail = max(40, limit - 72 - head)
        retained, omitted = prune_head_tail(
            clean,
            threshold_chars=limit,
            head_chars=head,
            tail_chars=tail,
        )
        if omitted > 0 and len(retained) <= limit:
            return retained
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _walk_ids(node: Any, bucket: dict[str, list[str]], seen: set[tuple[str, str]]) -> None:
    if sum(len(v) for v in bucket.values()) >= 32:
        return
    if isinstance(node, Mapping):
        for k, v in node.items():
            if k in _ID_KEYS and isinstance(v, str):
                clean = v.strip()
                pair = (k, clean)
                if clean and pair not in seen:
                    seen.add(pair)
                    bucket[k].append(clean)
            elif isinstance(v, Mapping | list | tuple):
                _walk_ids(v, bucket, seen)
    elif isinstance(node, list | tuple):
        for elem in node:
            _walk_ids(elem, bucket, seen)


def extract_blackboard_entries(
    outputs: Sequence[AgentOutput],
    *,
    round_index: int,
    air_gapped_agents: frozenset[str] = frozenset(),
    start_offset: int = 0,
) -> list[BlackboardEntry]:
    """Convert newly produced `AgentOutput` items into immutable `BlackboardEntry` records."""
    entries: list[BlackboardEntry] = []
    for idx, out in enumerate(outputs[start_offset:], start=start_offset + 1):
        id_bucket: dict[str, list[str]] = defaultdict(list)
        seen_pairs: set[tuple[str, str]] = set()
        citation_ids: list[str] = []
        if out.status != "error":
            for cite in out.citations:
                sid = cite.source_id.strip()
                if sid:
                    citation_ids.append(sid)
                    pair = ("source_id", sid)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        id_bucket["source_id"].append(sid)
            _walk_ids(out.artifacts, id_bucket, seen_pairs)

        questions: list[str] = []
        raw_q = out.artifacts.get("unresolved_questions")
        if isinstance(raw_q, list | tuple):
            for item in raw_q:
                clipped = _clip(str(item or "").strip(), _MAX_QUESTION_CHARS)
                if clipped and len(questions) < 4:
                    questions.append(clipped)
        abstained = bool(out.artifacts.get("abstained"))
        if not questions and abstained:
            missing = _clip(str(out.artifacts.get("missing_info") or "").strip(), _MAX_QUESTION_CHARS)
            if missing:
                questions.append(missing)

        visibility: ArtifactVisibility = (
            "public_safe" if out.agent in air_gapped_agents else "workspace_private"
        )
        summary = (
            f"[ERROR] {out.error or 'Specialist failed'}"
            if out.status == "error"
            else _clip(out.content.strip(), _MAX_SUMMARY_CHARS)
        )
        producer = f"{out.agent}[{out.task_id}]" if out.task_id else out.agent
        entries.append(
            BlackboardEntry(
                entry_id=f"bb_r{max(1, round_index)}_{idx}_{out.agent}",
                producer=producer,
                task_id=out.task_id,
                round_index=max(1, round_index),
                visibility=visibility,
                summary=summary,
                verified_ids={k: tuple(v) for k, v in id_bucket.items() if v},
                citation_ids=tuple(dict.fromkeys(citation_ids)),
                unresolved_questions=tuple(questions),
                abstained=abstained,
            )
        )
    return entries


def render_blackboard_handoff(
    entries: Sequence[BlackboardEntry],
    *,
    target_is_air_gapped: bool = False,
    include_prose: bool = True,
    max_chars: int = 3600,
) -> str:
    """Project permitted Blackboard entries into a bounded structured handoff block."""
    if not entries or max_chars <= 0:
        return ""
    visible = [
        e for e in entries if (not target_is_air_gapped or e.visibility == "public_safe")
    ]
    if not visible:
        return ""

    sections: list[str] = ["[Prior Round Handoff]"]
    provenance_rows: list[str] = []
    escalated: list[str] = []
    prose_entries: list[BlackboardEntry] = []

    for entry in visible:
        for key, vals in entry.verified_ids.items():
            for val in vals:
                if len(provenance_rows) < 16:
                    provenance_rows.append(f"{key}={val} | agent={entry.producer}")
        for q in entry.unresolved_questions:
            if len(escalated) < 4:
                escalated.append(f"[{entry.producer}] {q}")
        if entry.summary and not entry.summary.startswith("[ERROR]"):
            prose_entries.append(entry)

    if provenance_rows:
        sections.append("[Verified Entities]\n" + "\n".join(f"- {r}" for r in provenance_rows))
    if escalated:
        sections.append(
            "Unresolved Questions (ask user via ask_user_question): " + "; ".join(escalated)
        )

    if include_prose and prose_entries:
        used = sum(len(s) + 1 for s in sections)
        remaining = max_chars - used - 24
        if remaining >= 80:
            per_cap = max(80, remaining // len(prose_entries))
            for entry in prose_entries:
                prefix = f"- [{entry.producer}]: "
                sections.append(prefix + _clip(entry.summary, max(40, per_cap - len(prefix))))

    if len(sections) == 1:
        return ""
    rendered = "\n".join(sections)
    return _clip(rendered, max_chars) if len(rendered) > max_chars else rendered


def build_structured_handoff(
    prior_outputs: Sequence[AgentOutput],
    *,
    max_chars: int = 3000,
    include_prose: bool = True,
) -> str:
    """Build a bounded structured handoff block directly from prior-round specialist outputs."""
    if not prior_outputs or max_chars <= 0:
        return ""
    entries = extract_blackboard_entries(prior_outputs, round_index=1)
    return render_blackboard_handoff(
        entries,
        include_prose=include_prose,
        max_chars=max_chars,
    )


__all__ = [
    "build_structured_handoff",
    "extract_blackboard_entries",
    "render_blackboard_handoff",
]
