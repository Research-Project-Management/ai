"""Output validation pipeline node."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.curator import persist_curated_memories
from ai.orchestrator.governance.guards import CitationIntegrityGuard
from ai.orchestrator.governance.lifecycle import output_event
from ai.orchestrator.pipeline.executor.direct_tool_executor import resolve_space_id
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.output import DraftOutput
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.workflow.runtime import advance_runtime


async def validate(owner: Any, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
    """Run Harness verification and custom output guard validators."""
    draft = DraftOutput(
        content=state.get("final_response", ""),
        citations=tuple(state.get("citations") or ()),
        artifacts=dict(state.get("artifacts") or {}),
        agent_outputs=tuple(state.get("agent_outputs") or ()),
    )
    draft, verdict, stripped_citations = owner._harness.guard_and_verify_output(
        draft,
        state,
        registry=owner._registry,
        max_rounds=owner._max_rounds,
        config=config,
    )
    for guard in owner._output_guards:
        if isinstance(guard, CitationIntegrityGuard):
            continue
        draft = await guard.validate(draft, state, config)

    if verdict.should_replan and not owner._registry.is_empty:
        out_updates: dict[str, Any] = {
            "verification_feedback": verdict.feedback,
            "verification_retries": int(state.get("verification_retries", 0)) + 1,
            "artifacts": dict(draft.artifacts),
            "harness_telemetry": HarnessTelemetry(
                phantom_citations_stripped=stripped_citations,
                verifier_replans=1,
            ),
            "governance_events": [
                output_event(
                    state,
                    status="modify",
                    reason="output validation requested a corrective round",
                    metadata={
                        "verification_retries": int(state.get("verification_retries", 0)) + 1
                    },
                )
            ],
        }
        runtime_snapshot = state.get("runtime_snapshot")
        if runtime_snapshot is not None:
            snapshot, event = advance_runtime(
                runtime_snapshot,
                run_id=runtime_snapshot.run_id,
                phase="planning",
                sequence=len(state.get("runtime_events") or ()) + 1,
                round_index=int(state.get("round_count", 0)),
                reason="output validation requested a corrective round",
            )
            out_updates["runtime_snapshot"] = snapshot
            out_updates["runtime_events"] = [event]
        return out_updates

    profile = owner._active_profile(state, config)
    consolidated_ledger = owner._harness.consolidate_turn_ledger(
        state.get("entity_ledger") or (),
        state.get("blackboard") or (),
        draft.artifacts,
        blackboard_enabled=profile.handoff_blackboard,
    )
    space_id = resolve_space_id(state, config)
    if owner._space_memory is not None and space_id and profile.handoff_blackboard:
        await persist_curated_memories(
            owner._space_memory,
            space_id=space_id,
            blackboard=state.get("blackboard") or (),
            entity_ledger=consolidated_ledger,
        )
    out_updates: dict[str, Any] = {
        "messages": [AIMessage(content=draft.content)],
        "final_response": draft.content,
        "citations": list(draft.citations),
        "artifacts": dict(draft.artifacts),
        "verification_feedback": "",
        "governance_events": [
            output_event(
                state,
                status="allow",
                reason="output passed validation",
                metadata={"citations": len(draft.citations)},
            )
        ],
    }
    if consolidated_ledger:
        out_updates["entity_ledger"] = consolidated_ledger
    if stripped_citations > 0:
        out_updates["harness_telemetry"] = HarnessTelemetry(
            phantom_citations_stripped=stripped_citations
        )
    runtime_snapshot = state.get("runtime_snapshot")
    if runtime_snapshot is not None:
        snapshot, event = advance_runtime(
            runtime_snapshot,
            run_id=runtime_snapshot.run_id,
            phase="completed",
            sequence=len(state.get("runtime_events") or ()) + 1,
            round_index=int(state.get("round_count", 0)),
            reason="output passed validation",
        )
        out_updates["runtime_snapshot"] = snapshot
        out_updates["runtime_events"] = [event]
    return out_updates


__all__ = ["validate"]
