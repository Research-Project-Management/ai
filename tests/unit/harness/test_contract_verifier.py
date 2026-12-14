from __future__ import annotations

from ai.harness.verification.contract import verify_turn_completion
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.output import DraftOutput


def test_specialist_conflict_requires_bounded_replan() -> None:
    draft = DraftOutput(
        content="Conflicting review results.",
        artifacts={"output_conflicts": [{"task_id": "review"}]},
        agent_outputs=(
            AgentResult(agent="editor", task_id="review", content="accept"),
            AgentResult(agent="library", task_id="review", content="reject"),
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
