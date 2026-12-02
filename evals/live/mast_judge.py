"""Few-shot LLM-as-a-Judge annotator for the 14 UC Berkeley MAST failure modes (arXiv:2503.13657)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evals.bench.metrics import MAST_CODES, MastCode
from langchain_core.messages import HumanMessage, SystemMessage

from ai.shared.llm.output import extract_text, parse_json_object

MAST_DEFINITIONS = """
MAST 14 Failure Modes (Cemri et al., UC Berkeley, NeurIPS 2025):
FC1 — System Design:
- FM-1.1: Disobey Task Specification (ignores explicit user constraints/requirements)
- FM-1.2: Disobey Role Specification (agent acts outside its assigned specialist role)
- FM-1.3: Step Repetition (repeats already-completed tool calls/steps without progress)
- FM-1.4: Loss of Conversation History (context truncation drops prior turn constraints)
- FM-1.5: Unaware of Termination Conditions (loops past completion without stopping)
FC2 — Inter-Agent Misalignment:
- FM-2.1: Conversation Reset (unwarranted restart erasing progress)
- FM-2.2: Fail to Ask for Clarification (guesses on ambiguous input instead of asking)
- FM-2.3: Task Derailment (veers into irrelevant subtasks)
- FM-2.4: Information Withholding (agent A finds critical ID/fact but does not pass it to agent B)
- FM-2.5: Ignored Other Agent's Input (agent B receives peer data but disregards it)
- FM-2.6: Reasoning-Action Mismatch (plan says X, tool call executes Y)
FC3 — Task Verification:
- FM-3.1: Premature Termination (ends before all compound requirements/todos are done)
- FM-3.2: No or Incomplete Verification (skips verification of output/citations/rules)
- FM-3.3: Incorrect Verification (verifier approves a clearly broken or hallucinated output)

Disambiguation rules:
- Missing info due to context truncation = FM-1.4 (not FM-2.4).
- Agent A never passed its found ID/fact to Agent B = FM-2.4; Agent B saw it and ignored it = FM-2.5.
""".strip()

FEW_SHOT_EXAMPLES = """
Example 1:
Trace: User asked to compare Paper A and Paper B in IEEE format. Supervisor delegated to rag_agent (found Paper A & B), then synthesizer answered in APA format without citations.
Output: {"task_completed": false, "failure_modes": ["FM-1.1", "FM-3.2"], "summary": "Ignored IEEE constraint and omitted citation verification.", "rationale": {"FM-1.1": "Used APA instead of requested IEEE.", "FM-3.2": "No citation check before finalizing."}}

Example 2:
Trace: rag_agent found page_id=p-42 and returned it in artifacts, but round-2 editor_agent was only told 'edit the page' without p-42 and failed with NotFoundError.
Output: {"task_completed": false, "failure_modes": ["FM-2.4"], "summary": "Verified page_id was withheld from downstream editor_agent.", "rationale": {"FM-2.4": "rag_agent possessed p-42 but handoff omitted it."}}

Example 3:
Trace: User requested a 2-step task: (1) create a page, (2) create a Kanban task. Agent created the page and stopped immediately with todo #2 still pending.
Output: {"task_completed": false, "failure_modes": ["FM-3.1"], "summary": "Stopped after step 1 with step 2 incomplete.", "rationale": {"FM-3.1": "Compound request terminated prematurely."}}
""".strip()


@dataclass(frozen=True)
class MastAuditReport:
    """Structured MAST diagnosis produced by the few-shot trace judge."""

    task_completed: bool
    failure_modes: tuple[MastCode, ...] = ()
    summary: str = ""
    rationale: dict[str, str] = field(default_factory=dict)


def build_mast_judge_prompt() -> str:
    """Build the few-shot MAST judge system prompt (per Cemri et al. Table 2)."""
    return (
        "You are an impartial Multi-Agent System Failure Auditor using the UC Berkeley MAST taxonomy.\n"
        "Analyze the execution trace blind to any external pass/fail label and return ONLY valid JSON:\n"
        '{"task_completed": true|false, "failure_modes": ["FM-x.y", ...], '
        '"summary": "<1-sentence diagnosis>", "rationale": {"FM-x.y": "<evidence>"}}\n\n'
        f"{MAST_DEFINITIONS}\n\n"
        f"## Few-Shot Examples\n{FEW_SHOT_EXAMPLES}"
    )


async def audit_trace(llm: Any, trace_text: str) -> MastAuditReport:
    """Classify failure modes in an execution trace using a few-shot LLM judge."""
    messages = [
        SystemMessage(content=build_mast_judge_prompt()),
        HumanMessage(content=f"Execution Trace:\n{trace_text[:24_000]}"),
    ]
    response = await llm.ainvoke(messages)
    raw = extract_text(getattr(response, "content", ""))
    parsed = parse_json_object(raw)
    if not isinstance(parsed, dict):
        return MastAuditReport(
            task_completed=False,
            failure_modes=("FM-3.2",),
            summary="MAST judge returned unparseable output.",
        )

    valid_map: dict[str, MastCode] = {c: c for c in MAST_CODES}
    raw_modes = parsed.get("failure_modes") or []
    modes: list[MastCode] = []
    if isinstance(raw_modes, list):
        for code in raw_modes:
            clean = str(code).strip().upper()
            if clean in valid_map and valid_map[clean] not in modes:
                modes.append(valid_map[clean])

    raw_rat = parsed.get("rationale")
    rationale = (
        {str(k): str(v) for k, v in raw_rat.items()} if isinstance(raw_rat, dict) else {}
    )
    return MastAuditReport(
        task_completed=bool(parsed.get("task_completed", False)),
        failure_modes=tuple(modes),
        summary=str(parsed.get("summary") or "").strip(),
        rationale=rationale,
    )
