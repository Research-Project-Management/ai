"""Ensure every orchestrator prompt boundary emits release metadata."""

from ai.agents.editor.prompting.prompts import (
    build_planner_prompt as build_editor_planner_prompt,
)
from ai.agents.editor.prompting.prompts import (
    build_synthesizer_prompt as build_editor_synthesis_prompt,
)
from ai.agents.experiment.prompting.prompts import (
    build_planner_prompt as build_experiment_planner_prompt,
)
from ai.agents.experiment.prompting.prompts import (
    build_synthesizer_prompt as build_experiment_synthesis_prompt,
)
from ai.agents.library.prompting.prompts import (
    build_planner_prompt as build_library_planner_prompt,
)
from ai.agents.library.prompting.prompts import (
    build_synthesizer_prompt as build_library_synthesis_prompt,
)
from ai.agents.project.prompting.prompts import (
    build_planner_prompt as build_project_planner_prompt,
)
from ai.agents.project.prompting.prompts import (
    build_synthesizer_prompt as build_project_synthesis_prompt,
)
from ai.agents.rag.workflow.prompts import (
    build_grade_prompt,
    build_grounded_answer_prompt,
    build_query_preparation_prompt,
    build_support_prompt,
    build_verify_prompt,
)
from ai.agents.web_search.prompting.prompts import (
    build_coverage_prompt,
    build_search_planner_prompt,
    build_web_synthesis_prompt,
)
from ai.orchestrator.prompting.answer import (
    build_answer_system_prompt,
    build_fast_answer_system_prompt,
)
from ai.orchestrator.prompting.classifier import build_classification_messages
from ai.orchestrator.prompting.compaction import build_compaction_messages
from ai.orchestrator.prompting.context import (
    build_context_planning_messages,
)
from ai.orchestrator.prompting.supervisor import build_supervisor_prompt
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
    _assert_metadata(build_fast_answer_system_prompt(), "orchestrator.answer")
    _assert_metadata(build_answer_system_prompt(), "orchestrator.answer")
    _assert_metadata(build_supervisor_prompt("- library: research"), "orchestrator.supervisor")
    _assert_metadata(
        build_synthesis_prompt(findings="finding", citation_rule="cite", internal_names="agent"),
        "orchestrator.synthesis",
    )


def test_orchestrator_control_prompts_are_registry_versioned() -> None:
    classifier_message = build_classification_messages(
        user_text="find papers", classification_context=None
    )[0]
    _assert_metadata(classifier_message, "orchestrator.classifier")
    assert "unspecified project" in str(classifier_message.content)
    assert "target identifier" in str(classifier_message.content)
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


def test_specialist_prompt_builders_are_registry_versioned() -> None:
    prompts = (
        (build_editor_planner_prompt("tools", step=1, max_steps=3), "agent.editor.planner"),
        (
            build_editor_synthesis_prompt(has_patches=True, has_citations=False),
            "agent.editor.synthesis",
        ),
        (
            build_experiment_planner_prompt("tools", step=1, max_steps=3),
            "agent.experiment.planner",
        ),
        (
            build_experiment_synthesis_prompt(has_exported_assets=True, has_widgets=False),
            "agent.experiment.synthesis",
        ),
        (build_library_planner_prompt("tools", step=1, max_steps=3), "agent.library.planner"),
        (build_library_synthesis_prompt(), "agent.library.synthesis"),
        (build_project_planner_prompt("tools", step=1, max_steps=3), "agent.project.planner"),
        (build_project_synthesis_prompt(has_widgets=True), "agent.project.synthesis"),
        (
            build_query_preparation_prompt(attempt=1, max_queries=3),
            "agent.rag.query_preparation",
        ),
        (build_grade_prompt(max_queries=3), "agent.rag.grade"),
        (build_verify_prompt(), "agent.rag.verify"),
        (build_support_prompt(), "agent.rag.support"),
        (build_grounded_answer_prompt(), "agent.rag.grounded_answer"),
        (
            build_search_planner_prompt(
                round_index=1,
                max_sub_queries=3,
                has_seed_urls=False,
                prior_queries=(),
            ),
            "agent.web_search.planner",
        ),
        (build_coverage_prompt(max_queries=3), "agent.web_search.coverage"),
        (
            build_web_synthesis_prompt(),
            "agent.web_search.synthesis",
        ),
    )
    for prompt, prompt_id in prompts:
        _assert_metadata(prompt, prompt_id)
