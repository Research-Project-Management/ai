"""Shared synthesis step and observation/peer-finding formatting helpers for tool agents."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp

from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import (
    extract_text,
    is_unexpected_tool_call_error,
    strip_reasoning,
    with_nostream,
    without_nostream,
)
from ai.shared.prompting.composer import build_prompt_message


def format_conversation_tail(tail: Sequence[str] | None) -> str:
    """Format recent conversation lines as an optional prompt prefix."""
    if not tail:
        return ""
    return "Recent conversation:\n" + "\n".join(tail) + "\n\n"


def format_peer_findings(peer_findings: Sequence[Mapping[str, Any]]) -> str:
    """Format prior findings and citation provenance from peer specialist agents."""
    if not peer_findings:
        return ""
    lines: list[str] = ["## Findings from Peer Specialists"]
    for finding in peer_findings:
        agent = str(finding.get("agent") or "peer")
        content = str(finding.get("content") or "").strip()
        parts: list[str] = [f"### From `{agent}`"]
        if content:
            parts.append(content)
        typed_finding = finding.get("finding")
        if isinstance(typed_finding, Mapping):
            statement = str(typed_finding.get("statement") or "").strip()
            evidence_ids = typed_finding.get("evidence_ids") or ()
            if statement:
                parts.append(
                    "Finding: "
                    + statement
                    + (
                        f"\nEvidence IDs: {', '.join(map(str, evidence_ids))}"
                        if evidence_ids
                        else ""
                    )
                )
        typed_evidence = finding.get("evidence_set")
        if isinstance(typed_evidence, Mapping):
            status = str(typed_evidence.get("status") or "").strip()
            if status:
                parts.append(f"Evidence status: {status}")
        raw_proposals = finding.get("source_proposals")
        if isinstance(raw_proposals, Sequence) and not isinstance(raw_proposals, str | bytes):
            proposal_lines = [
                str(item.get("url") or "").strip()
                for item in raw_proposals[:10]
                if isinstance(item, Mapping) and str(item.get("url") or "").strip()
            ]
            if proposal_lines:
                parts.append(
                    "Source proposals:\n" + "\n".join(f"- {url}" for url in proposal_lines)
                )
        raw_cites = finding.get("citations")
        if isinstance(raw_cites, Sequence) and not isinstance(raw_cites, str | bytes) and raw_cites:
            cite_lines: list[str] = []
            for idx, cite in enumerate(raw_cites, start=1):
                if not isinstance(cite, Mapping):
                    continue
                cite_parts = [f"[{idx}]"]
                sid = str(cite.get("source_id") or "").strip()
                title = str(cite.get("title") or "").strip()
                page = cite.get("page")
                url = str(cite.get("url") or "").strip()
                if sid:
                    cite_parts.append(f"(id={sid})")
                if title:
                    cite_parts.append(title)
                if page is not None:
                    cite_parts.append(f"(p. {page})")
                if url:
                    cite_parts.append(url)
                cite_lines.append(" ".join(cite_parts))
            if cite_lines:
                parts.append("Citations:\n" + "\n".join(cite_lines))
        raw_assets = finding.get("exported_assets")
        if (
            isinstance(raw_assets, Sequence)
            and not isinstance(raw_assets, str | bytes)
            and raw_assets
        ):
            asset_blocks: list[str] = []
            for asset in raw_assets[:3]:
                if not isinstance(asset, Mapping):
                    continue
                kind = str(asset.get("kind") or "asset")
                payload = asset.get("payload")
                snippet_txt = ""
                if isinstance(payload, Mapping):
                    snippet_txt = str(payload.get("latex") or payload.get("content") or "").strip()
                if snippet_txt:
                    asset_blocks.append(f"[{kind}]\n{snippet_txt[:4000]}")
            if asset_blocks:
                parts.append("Exported Structured Assets:\n" + "\n\n".join(asset_blocks))
        lines.append("\n".join(parts))
    return "\n\n".join(lines)


def format_tool_observations(
    observations: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = 14_000,
) -> str:
    """Serialize compact tool observations with tail truncation."""
    if not observations:
        return "Tool observations: (none yet)"
    rendered = json.dumps(list(observations), ensure_ascii=False, indent=2)
    if len(rendered) > max_chars:
        rendered = rendered[-max_chars:]
    return f"Tool observations so far:\n{rendered}"


async def run_synthesize_step(
    llm: ChatRunnable,
    *,
    draft_answer: str | None,
    allow_draft_fast_path: bool = True,
    system_prompt: str,
    user_content: str,
    conversation_tail: Sequence[str] | None = None,
    prior_usage: RunUsage | None = None,
    config: RunnableConfig,
    allow_streaming: bool = True,
) -> dict[str, Any]:
    """Run final response synthesis with optional draft fast-path and RunUsage merge."""
    draft = str(draft_answer or "").strip()
    if draft and allow_draft_fast_path:
        return {"final_answer": draft}

    full_user_content = format_conversation_tail(conversation_tail) + user_content
    synth_messages = [
        build_prompt_message(system_prompt),
        HumanMessage(content=full_user_content),
    ]
    call_config = without_nostream(config) if allow_streaming else with_nostream(config)
    try:
        response = await llm.ainvoke(synth_messages, config=call_config)
    except GraphBubbleUp:
        raise
    except Exception as exc:
        if not is_unexpected_tool_call_error(exc):
            raise
        retry_messages = [
            build_prompt_message(
                system_prompt
                + "\n\nCRITICAL: Respond in plain text only. Do NOT invoke any function or tool."
            ),
            HumanMessage(content=full_user_content),
        ]
        response = await llm.ainvoke(retry_messages, config=call_config)
    base_usage = prior_usage or RunUsage()
    return {
        "final_answer": strip_reasoning(extract_text(response.content)),
        "usage": base_usage.merge(RunUsage.from_message(response)),
    }
