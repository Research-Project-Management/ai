from ai.shared.prompting.contracts import PromptDefinition
from ai.shared.prompting.evaluation import PromptCase, evaluate_prompt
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
    evaluation = evaluate_prompt(
        prompt_id="p", version="2", rendered_text="Role\nTask", cases=(PromptCase("smoke"),)
    )
    manager.promote_to_canary("p", "2", evaluation=evaluation)
    manager.promote_to_active("p", "2", evaluation=evaluation)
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


def test_prompt_specific_rollback_threshold_emits_signal_without_mutation() -> None:
    registry = PromptRegistry(
        (
            PromptDefinition(
                prompt_id="p",
                version="1",
                use_case="response",
                model_profile="response",
                rollback_threshold=0.75,
                rollback_min_samples=2,
            ),
        )
    )
    manager = PromptReleaseManager(registry)
    before = manager.phase("p", "1")
    manager.record_feedback(PromptFeedback("p", "1", 0.6, "reviewer-a"))
    insufficient = manager.rollback_signal("p", "1")
    assert not insufficient.triggered
    assert insufficient.reason == "insufficient_feedback_samples"

    manager.record_feedback(PromptFeedback("p", "1", 0.7, "reviewer-b"))
    signal = manager.rollback_signal("p", "1")
    assert signal.triggered
    assert signal.observed_score is not None
    assert abs(signal.observed_score - 0.65) < 1e-9
    assert signal.reason == "quality_below_threshold"
    assert manager.phase("p", "1") == before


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


def test_prompt_promotion_requires_matching_passing_offline_evidence() -> None:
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
    failed = evaluate_prompt(
        prompt_id="p",
        version="2",
        rendered_text="Role",
        cases=(PromptCase("required", ("Task",)),),
    )
    try:
        manager.promote_to_canary("p", "2", evaluation=failed)
    except ValueError as exc:
        assert "regression failed" in str(exc)
    else:
        raise AssertionError("failed offline evidence must block canary promotion")

    wrong_candidate = evaluate_prompt(
        prompt_id="p", version="1", rendered_text="Role\nTask", cases=(PromptCase("smoke"),)
    )
    try:
        manager.promote_to_active("p", "2", evaluation=wrong_candidate)
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("mismatched evidence must block active promotion")
