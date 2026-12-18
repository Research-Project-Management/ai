from ai.shared.prompting.composer import (
    PromptComposer,
    build_prompt_message,
    versioned_prompt,
)
from ai.shared.prompting.contracts import PromptDefinition
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY, PromptRegistry
from ai.shared.resilience.audit_context import _extract_prompt_metadata


def test_prompt_registry_resolves_latest_active_version() -> None:
    registry = PromptRegistry(
        (
            PromptDefinition(
                prompt_id="test.supervisor",
                version="1",
                use_case="supervisor",
                model_profile="control",
                status="deprecated",
            ),
            PromptDefinition(
                prompt_id="test.supervisor",
                version="2",
                use_case="supervisor",
                model_profile="control",
            ),
        )
    )
    assert registry.get("test.supervisor").version == "2"


def test_prompt_composer_emits_deterministic_trace_metadata() -> None:
    definition = PromptDefinition(
        prompt_id="test.direct",
        version="1",
        use_case="response",
        model_profile="response",
    )
    rendered = PromptComposer().compose(
        definition,
        sections=(("role", "Role"), ("task", "Task")),
    )
    assert rendered.text == "Role\n\nTask"
    assert rendered.metadata.prompt_id == "test.direct"
    assert rendered.metadata.owner == "platform"
    assert rendered.metadata.section_names == ("role", "task")
    assert len(rendered.metadata.prompt_hash) == 64


def test_prompt_metadata_can_be_recovered_from_model_messages() -> None:
    rendered = PromptComposer().compose(
        PromptDefinition(
            prompt_id="test.classifier",
            version="1",
            use_case="classifier",
            model_profile="control",
        ),
        sections=(("system", "Classify"),),
    )

    class Message:
        additional_kwargs = rendered.metadata.model_dump()

    assert _extract_prompt_metadata([Message()]) == (
        "test.classifier",
        "1",
        rendered.metadata.prompt_hash,
    )


def test_agent_prompt_families_are_registered_and_versioned() -> None:
    expected = {
        "agent.editor.planner",
        "agent.editor.synthesis",
        "agent.experiment.planner",
        "agent.experiment.synthesis",
        "agent.library.planner",
        "agent.library.synthesis",
        "agent.project.planner",
        "agent.project.synthesis",
        "agent.rag.query_preparation",
        "agent.rag.grade",
        "agent.rag.verify",
        "agent.rag.support",
        "agent.rag.grounded_answer",
        "agent.web_search.planner",
        "agent.web_search.coverage",
        "agent.web_search.synthesis",
    }
    registered = {definition.prompt_id for definition in DEFAULT_PROMPT_REGISTRY.list()}
    assert expected <= registered
    assert all(DEFAULT_PROMPT_REGISTRY.get(prompt_id).version == "1" for prompt_id in expected)


def test_versioned_prompt_preserves_builder_output() -> None:
    @versioned_prompt("orchestrator.direct")
    def build_prompt(*, subject: str) -> str:
        return f"Answer about {subject}."

    prompt = build_prompt(subject="context")
    assert prompt == "Answer about context."
    message = build_prompt_message(prompt)
    assert message.additional_kwargs["prompt_id"] == "orchestrator.direct"
    assert message.additional_kwargs["version"] == "1"
    assert len(message.additional_kwargs["prompt_hash"]) == 64


def test_prompt_retry_suffix_preserves_registry_metadata() -> None:
    @versioned_prompt("orchestrator.supervisor")
    def build_prompt() -> str:
        return "Route the request."

    prompt = build_prompt()
    message = build_prompt_message(prompt, suffix="Return JSON only.")
    assert message.content == "Route the request.\n\nReturn JSON only."
    assert message.additional_kwargs["prompt_id"] == "orchestrator.supervisor"
    assert message.additional_kwargs["version"] == "1"
    assert len(message.additional_kwargs["prompt_hash"]) == 64
