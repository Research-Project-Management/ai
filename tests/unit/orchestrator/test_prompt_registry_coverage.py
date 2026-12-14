"""Ensure every orchestrator prompt boundary emits release metadata."""

from ai.orchestrator.prompting.classifier import build_classification_messages
from ai.orchestrator.prompting.compaction import build_compaction_messages
from ai.orchestrator.prompting.context_planner import build_context_planning_messages
from ai.orchestrator.prompting.prompts import (
    build_direct_system_prompt,
    build_fast_direct_system_prompt,
    build_supervisor_prompt,
)
from ai.orchestrator.prompting.synthesis import build_synthesis_prompt
from ai.shared.prompting.composer import build_prompt_message


def _assert_metadata(message: object, prompt_id: str) -> None:
    if isinstance(message, str):
        message = build_prompt_message(message)
    metadata = getattr(message, "additional_kwargs", {})
    assert metadata["prompt_id"] == prompt_id
    assert metadata["version"]
    assert metadata["prompt_hash"]


def test_orchestrator_prompt_builders_are_registry_versioned() -> None:
    _assert_metadata(build_fast_direct_system_prompt(), "orchestrator.direct")
    _assert_metadata(build_direct_system_prompt(), "orchestrator.direct")
    _assert_metadata(build_supervisor_prompt("- library: research"), "orchestrator.supervisor")
    _assert_metadata(
        build_synthesis_prompt(findings="finding", citation_rule="cite", internal_names="agent"),
        "orchestrator.synthesis",
    )


def test_orchestrator_control_prompts_are_registry_versioned() -> None:
    _assert_metadata(
        build_classification_messages(user_text="find papers", classification_context=None)[0],
        "orchestrator.classifier",
    )
    _assert_metadata(
        build_context_planning_messages(
            available_keys=("messages",),
            classification=None,
            classification_context=None,
            latest_request="find papers",
        )[0],
        "orchestrator.context_planner",
    )
    _assert_metadata(
        build_compaction_messages(
            existing_summary=None,
            newly_shadowed="old turn",
            max_summary_chars=500,
        )[0],
        "orchestrator.context_compaction",
    )
