from ai.shared.prompting.contracts import PromptDefinition
from ai.shared.prompting.lifecycle import PromptFeedback, PromptReleaseManager
from ai.shared.prompting.registry import PromptRegistry


def test_prompt_release_manager_can_canary_promote_and_rollback() -> None:
    registry = PromptRegistry(
        (
            PromptDefinition(
                prompt_id="p", version="1", use_case="response", model_profile="response"
            ),
            PromptDefinition(
                prompt_id="p", version="2", use_case="response", model_profile="response"
            ),
        )
    )
    manager = PromptReleaseManager(registry)
    manager.promote_to_canary("p", "2")
    manager.promote_to_active("p", "2")
    assert manager.phase("p", "2") == "active"
    assert manager.rollback("p") == "1"
    assert manager.phase("p", "1") == "active"


def test_prompt_feedback_is_reviewed_data_only() -> None:
    registry = PromptRegistry(
        (
            PromptDefinition(
                prompt_id="p", version="1", use_case="response", model_profile="response"
            ),
        )
    )
    manager = PromptReleaseManager(registry)
    manager.record_feedback(PromptFeedback(prompt_id="p", version="1", score=1.4, source="review"))
    assert manager.feedback()[0].score == 1.0
    assert manager.phase("p", "1") == "active"


def test_prompt_canary_selection_is_deterministic() -> None:
    registry = PromptRegistry(
        (
            PromptDefinition(
                prompt_id="p", version="1", use_case="response", model_profile="response"
            ),
            PromptDefinition(
                prompt_id="p", version="2", use_case="response", model_profile="response"
            ),
        )
    )
    manager = PromptReleaseManager(registry)
    first = manager.select_version(
        "p", stable_version="1", canary_version="2", rollout_percent=50, rollout_key="run-1"
    )
    second = manager.select_version(
        "p", stable_version="1", canary_version="2", rollout_percent=50, rollout_key="run-1"
    )
    assert first == second
