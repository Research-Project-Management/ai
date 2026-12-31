"""Synthesis pipeline node."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.budget import resolve_turn_budget
from ai.orchestrator.pipeline.synthesizer.synthesis import (
    find_output_conflicts,
    merge_specialist_artifacts,
    prepare_synthesis_bundle,
)
from ai.orchestrator.runtime import RuntimeController
from ai.shared.citations.markers import select_indexed_citations
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.history.session import SessionSummary
from ai.shared.contracts.output import DraftOutput
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.output import extract_text, strip_reasoning, with_nostream

runtime_controller = RuntimeController()


async def synthesize(owner: Any, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
    """Aggregate specialist outputs and synthesize the final cited response."""
    outputs = state.get("agent_outputs", [])
    merged_artifacts = merge_specialist_artifacts(outputs)
    conflicts = find_output_conflicts(outputs)
    if conflicts:
        merged_artifacts["output_conflicts"] = list(conflicts)

    # Pre-check closed-loop completion verifier before invoking LLM synthesis to avoid streaming
    # an incomplete partial answer when a corrective round will be scheduled.
    pre_draft = DraftOutput(
        content="",
        citations=(),
        artifacts=merged_artifacts,
        agent_outputs=tuple(outputs),
    )
    _, pre_verdict, _ = owner._harness.guard_and_verify_output(
        pre_draft,
        state,
        registry=owner._registry,
        max_rounds=owner._max_rounds,
        config=config,
    )
    usage = state.get("usage")
    budget_exhausted = (
        owner._max_turn_tokens is not None
        and isinstance(usage, RunUsage)
        and usage.total_tokens >= owner._max_turn_tokens
    )
    if pre_verdict.should_replan and not owner._registry.is_empty and not budget_exhausted:
        return {
            "final_response": "",
            "citations": [],
            "artifacts": merged_artifacts,
            "usage": RunUsage(),
        }

    turn_usage = RunUsage()
    forced_summary: SessionSummary | None = None
    synth_llm_hops = 0
    if (
        not budget_exhausted
        and len(outputs) == 1
        and outputs[0].status == "ok"
        and outputs[0].content.strip()
        and (outputs[0].is_final or bool(outputs[0].citations))
    ):
        content = outputs[0].content
        merged_citations = list(outputs[0].citations)
    else:
        synth_prompt, merged_citations = prepare_synthesis_bundle(outputs)
        call_cfg = with_nostream(config) if owner._has_blocking_guards else config
        response, turn_usage, forced_summary = await owner._invoker.invoke(
            state=state,
            config=config,
            system_prompt=synth_prompt,
            call_cfg=call_cfg,
            budget=resolve_turn_budget(state),
        )
        synth_llm_hops = 1
        content = strip_reasoning(extract_text(response.content))
        profile = owner._active_profile(state, config)
        if profile.provenance_gate:
            merged_citations = select_indexed_citations(
                content,
                merged_citations,
            )

    updates: dict[str, Any] = {
        "final_response": content,
        "citations": merged_citations,
        "artifacts": merged_artifacts,
        "usage": turn_usage,
    }
    runtime_snapshot = state.get("runtime_snapshot")
    if runtime_snapshot is not None:
        snapshot, event = runtime_controller.advance(
            runtime_snapshot,
            run_id=runtime_snapshot.run_id,
            phase="synthesizing",
            sequence=len(state.get("runtime_events") or ()) + 1,
            round_index=int(state.get("round_count", 0)),
            reason="specialist outputs are ready for synthesis",
        )
        updates["runtime_snapshot"] = snapshot
        updates["runtime_events"] = [event]
    if synth_llm_hops > 0:
        updates["harness_telemetry"] = HarnessTelemetry(llm_hops=synth_llm_hops)
    if forced_summary is not None:
        updates["session_summary"] = forced_summary
    return updates


__all__ = ["synthesize"]
