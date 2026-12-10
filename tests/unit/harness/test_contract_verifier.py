from __future__ import annotations

from ai.harness.verification.contract import verify_turn_completion
from ai.shared.contracts.agent_spec import AgentOutput
from ai.shared.contracts.orchestration import AgentRegistry, DraftOutput


def test_specialist_conflict_requires_bounded_replan() -> None:
    draft = DraftOutput(
        content="Conflicting review results.",
        artifacts={"output_conflicts": [{"task_id": "review"}]},
        agent_outputs=(
            AgentOutput(agent="editor", task_id="review", content="accept"),
            AgentOutput(agent="library", task_id="review", content="reject"),
        ),
    )

    verdict = verify_turn_completion(
        draft,
        {"round_count": 1, "verification_retries": 0},
        registry=AgentRegistry(),
        max_rounds=3,
    )

    assert verdict.should_replan is True
    assert "specialist_output_conflict" in verdict.failure_codes
