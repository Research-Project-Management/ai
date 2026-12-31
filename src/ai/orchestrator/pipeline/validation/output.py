"""Output validation pipeline node."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from ai.orchestrator.governance.guards import CitationIntegrityGuard
from ai.orchestrator.handoff.pipeline import consolidate_ledger
from ai.orchestrator.runtime import RuntimeController
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.output import DraftOutput
from ai.shared.contracts.workflow.state import WorkflowState

runtime_controller = RuntimeController()


async def validate(owner: Any, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
    """Run Harness verification and custom output guard validators."""
    draft = DraftOutput(
        content=state.get("final_response", ""),
        citations=tuple(state.get("citations") or ()),
        artifacts=dict(state.get("artifacts") or {}),
        agent_outputs=tuple(state.get("agent_outputs") or ()),
    )
    for guard in owner._output_guards:
        if isinstance(guard, CitationIntegrityGuard):
            continue
        draft = await guard.validate(draft, state, config)
    language_validation = draft.artifacts.get("language_validation")
    if (
        isinstance(language_validation, dict)
        and language_validation.get("passed") is False
        and not owner._registry.is_empty
        and int(state.get("verification_retries", 0)) < owner._max_rounds
    ):
        retry_count = int(state.get("verification_retries", 0)) + 1
        feedback = (
            "The previous draft violated the language contract. Rewrite the answer strictly "
            f"in the user's language ({language_validation.get('expected', 'the user language')}); "
            "do not translate, add bilingual text, or use another script."
        )
        return {
            "verification_feedback": feedback,
            "verification_retries": retry_count,
            "artifacts": dict(draft.artifacts),
            "harness_telemetry": HarnessTelemetry(verifier_replans=1),
            "governance_events": [
                owner._governance.output_event(
                    state,
                    status="modify",
                    reason="language validation requested a corrective round",
                    metadata={"verification_retries": retry_count},
                )
            ],
        }
    if isinstance(language_validation, dict) and language_validation.get("passed") is False:
        expected = str(language_validation.get("expected") or "en")
        safe_message = (
            "Tôi chưa thể tạo câu trả lời đáng tin cậy đúng ngôn ngữ yêu cầu. Vui lòng thử lại."
            if expected == "vi"
            else "I could not produce a reliable answer in the requested language. Please try again."
        )
        draft = draft.model_copy(
            update={
                "content": safe_message,
                "artifacts": {
                    **draft.artifacts,
                    "language_validation": {**language_validation, "passed": True, "fallback": True},
                },
            }
        )
    # Verify the final draft. A transforming guard must not invalidate the
    # groundedness/citation verdict that was computed for an earlier draft.
    draft, verdict, stripped_citations = owner._harness.guard_and_verify_output(
        draft,
        state,
        registry=owner._registry,
        max_rounds=owner._max_rounds,
        config=config,
    )

    if verdict.should_replan and not owner._registry.is_empty:
        out_updates: dict[str, Any] = {
            "verification_feedback": verdict.feedback,
            "verification_retries": int(state.get("verification_retries", 0)) + 1,
            "artifacts": dict(draft.artifacts),
            "harness_telemetry": HarnessTelemetry(verifier_replans=1),
            "governance_events": [
                owner._governance.output_event(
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
            snapshot, event = runtime_controller.advance(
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
    consolidated_ledger = consolidate_ledger(
        state.get("entity_ledger") or (),
        state.get("blackboard") or (),
        draft.artifacts,
        enabled=profile.handoff_blackboard,
    )
    out_updates: dict[str, Any] = {
        "messages": [AIMessage(content=draft.content)],
        "final_response": draft.content,
        "citations": list(draft.citations),
        "artifacts": dict(draft.artifacts),
        "verification_feedback": "",
        "governance_events": [
            owner._governance.output_event(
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
        snapshot, event = runtime_controller.advance(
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
