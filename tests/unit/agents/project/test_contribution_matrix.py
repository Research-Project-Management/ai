"""Unit tests for scientific Researcher Contribution Matrix (Fractional Counting, CRediT, MCDA)."""

from __future__ import annotations

import httpx
import pytest

from ai.agents.project.analytics.contribution_matrix import (
    ContributionRubricWeights,
    evaluate_member_contributions,
)
from ai.agents.project.gateway.contracts import ProjectMember, ProjectScope
from ai.agents.project.gateway.http import HttpProjectGateway
from ai.agents.project.tools.analytics_commands import (
    MemberContributionsArgs,
    SummarizeMemberArgs,
    handle_get_member_contributions,
    handle_summarize_member_work_items,
)
from ai.agents.project.tools.contracts import ProjectToolRuntime


def test_default_mode_reports_six_axes_and_credit_roles_without_hidden_composite_score() -> None:
    # 2 solo tasks + 1 co-assigned task (0.5 each) => total fractional = 3.0 (not inflated to 4!)
    rows = [
        {
            "userId": "u-alice",
            "name": "Alice",
            "total": 3,
            "inProgress": 0,
            "completed": 3,
            "fractionalCompleted": 2.5,
            "highPriorityCompleted": 2,
            "overdue": 0,
            "pagesCount": 4,
            "libraryNotesCount": 2,
            "experimentRunsCount": 8,
            "peerReviewCommentsCount": 1,
        },
        {
            "userId": "u-bob",
            "name": "Bob",
            "total": 1,
            "inProgress": 0,
            "completed": 1,
            "fractionalCompleted": 0.5,
            "highPriorityCompleted": 0,
            "overdue": 0,
            "pagesCount": 6,
            "libraryNotesCount": 8,
            "experimentRunsCount": 2,
            "peerReviewCommentsCount": 9,
        },
    ]

    result = evaluate_member_contributions(rows)
    assert result["mode"] == "multi_axis_evidence"
    assert result["effective_weights"] is None
    assert result["project_denominators"] == {
        "total_fractional_completed_tasks": 3.0,
        "total_high_priority_completed_tasks": 2,
        "total_manuscript_pages": 10,
        "total_literature_notes": 10,
        "total_experiment_runs": 10,
        "total_peer_review_comments": 10,
    }

    alice, bob = result["members"][0], result["members"][1]
    assert alice["composite_mcda_pct"] is None
    assert bob["composite_mcda_pct"] is None

    # Fractional shares sum strictly to 100.0% (83.33% + 16.67%)
    total_exec_pct = round(
        alice["axis_shares_pct"]["execution_fractional"]
        + bob["axis_shares_pct"]["execution_fractional"],
        2,
    )
    assert total_exec_pct == 100.0
    assert alice["axis_shares_pct"]["high_priority_execution"] == 100.0
    assert alice["axis_shares_pct"]["experiment_runs"] == 80.0
    assert bob["axis_shares_pct"]["manuscript_pages"] == 60.0
    assert bob["axis_shares_pct"]["literature_notes"] == 80.0
    assert bob["axis_shares_pct"]["peer_review_comments"] == 90.0

    assert "Investigation & Software (Lead)" in alice["credit_taxonomy_evidence"]
    assert "Investigation & Validation (Experiments)" in alice["credit_taxonomy_evidence"]
    assert "Writing - Original Draft" in bob["credit_taxonomy_evidence"]
    assert "Writing - Review & Editing" in bob["credit_taxonomy_evidence"]


def test_mcda_mode_renormalizes_when_axis_is_empty_and_emits_formula_trace() -> None:
    rows = [
        {
            "userId": "u-alice",
            "name": "Alice",
            "total": 4,
            "completed": 4,
            "fractionalCompleted": 4.0,
            "highPriorityCompleted": 3,
            "pagesCount": 1,
            "libraryNotesCount": 0,
            "experimentRunsCount": 3,
            "peerReviewCommentsCount": 0,
        },
        {
            "userId": "u-bob",
            "name": "Bob",
            "total": 4,
            "completed": 4,
            "fractionalCompleted": 4.0,
            "highPriorityCompleted": 1,
            "pagesCount": 3,
            "libraryNotesCount": 0,
            "experimentRunsCount": 1,
            "peerReviewCommentsCount": 0,
        },
    ]

    # Literature has 0 notes across project -> (0.5, 0.3, 0.2) renormalizes to (0.625, 0.375, 0.0)
    result = evaluate_member_contributions(
        rows,
        weights=ContributionRubricWeights(
            execution_weight=0.5,
            manuscript_weight=0.3,
            literature_weight=0.2,
        ),
    )
    assert result["mode"] == "mcda_weighted"
    assert result["inactive_axes_excluded"] == ["literature"]
    assert result["effective_weights"] == {
        "execution": 0.625,
        "manuscript": 0.375,
        "literature": 0.0,
        "experiments": 0.0,
        "peer_review": 0.0,
    }

    alice, bob = result["members"][0], result["members"][1]
    # Alice: 0.625 * 50% + 0.375 * 25% = 31.25 + 9.375 = 40.62%
    # Bob:   0.625 * 50% + 0.375 * 75% = 31.25 + 28.125 = 59.38%
    assert alice["composite_mcda_pct"] == 40.62
    assert bob["composite_mcda_pct"] == 59.38
    assert round(alice["composite_mcda_pct"] + bob["composite_mcda_pct"], 2) == 100.0
    assert "0.625 * 50.00% (execution)" in alice["formula_trace"]


def test_mcda_mode_supports_experiments_and_peer_review_weights() -> None:
    rows = [
        {
            "user_id": "u-exp",
            "name": "Experimenter",
            "completed": 0,
            "fractional_completed": 0.0,
            "pages_count": 0,
            "library_notes_count": 0,
            "experiment_runs_count": 4,
            "peer_review_comments_count": 1,
        },
        {
            "user_id": "u-rev",
            "name": "Reviewer",
            "completed": 0,
            "fractional_completed": 0.0,
            "pages_count": 0,
            "library_notes_count": 0,
            "experiment_runs_count": 0,
            "peer_review_comments_count": 3,
        },
    ]

    result = evaluate_member_contributions(
        rows,
        weights=ContributionRubricWeights(
            experiments_weight=0.6,
            peer_review_weight=0.4,
        ),
    )
    exp_member, rev_member = result["members"][0], result["members"][1]
    assert exp_member["credit_taxonomy_evidence"] == [
        "Investigation & Validation (Experiments)",
        "Writing - Review & Editing",
    ]
    assert rev_member["credit_taxonomy_evidence"] == ["Writing - Review & Editing"]
    # Experimenter: 0.6 * 100% + 0.4 * 25% = 70.0%
    # Reviewer:     0.6 * 0%   + 0.4 * 75% = 30.0%
    assert exp_member["composite_mcda_pct"] == 70.0
    assert rev_member["composite_mcda_pct"] == 30.0


@pytest.mark.asyncio
async def test_get_member_contributions_tool_fetches_canonical_breakdown_route() -> None:
    seen_path = ""
    seen_params: dict[str, str] = {}

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal seen_path
        seen_path = req.url.path
        seen_params.update(dict(req.url.params))
        if req.url.path == "/api/v1/spaces/p-lab/work-items":
            return httpx.Response(200, json={"workItems": [], "total": 5})
        return httpx.Response(
            200,
            json={
                "projectId": "p-lab",
                "milestoneId": "ms-neurips",
                "byMember": [
                    {
                        "userId": "u-ha",
                        "name": "Le Thu Ha",
                        "total": 5,
                        "inProgress": 1,
                        "completed": 4,
                        "fractionalCompleted": 3.5,
                        "highPriorityCompleted": 2,
                        "overdue": 0,
                        "pagesCount": 2,
                        "libraryNotesCount": 5,
                        "experimentRunsCount": 3,
                        "peerReviewCommentsCount": 4,
                    }
                ],
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    gw = HttpProjectGateway(
        base_url="http://backend.test",
        http_client=client,
        token_provider=lambda: "tok",
    )
    runtime = ProjectToolRuntime(
        gateway=gw,
        scope=ProjectScope(project_id="p-lab", space_id="p-lab", user_id="u-lead"),
    )
    runtime.members_by_project["p-lab"] = [
        ProjectMember(user_id="u-ha", name="Le Thu Ha", email="ha@lab.edu")
    ]

    res = await handle_get_member_contributions(
        runtime,
        MemberContributionsArgs(member="Le Thu Ha", milestone_id="ms-neurips"),
    )
    assert res.status == "ok"
    assert seen_path == "/api/v1/spaces/p-lab/analytics/breakdown"
    assert seen_params["milestoneId"] == "ms-neurips"
    assert res.data["mode"] == "multi_axis_evidence"
    assert len(res.data["members"]) == 1
    assert res.data["members"][0]["fractional_completed"] == 3.5
    assert res.data["members"][0]["experiment_runs_count"] == 3
    assert res.data["members"][0]["peer_review_comments_count"] == 4

    weighted = await handle_get_member_contributions(
        runtime,
        MemberContributionsArgs(
            member="Le Thu Ha",
            experiments_weight=0.6,
            peer_review_weight=0.4,
        ),
    )
    assert weighted.status == "ok"
    assert weighted.data["mode"] == "mcda_weighted"
    assert weighted.data["effective_weights"]["experiments"] == 0.6
    assert weighted.data["effective_weights"]["peer_review"] == 0.4
    assert weighted.data["members"][0]["composite_mcda_pct"] == 100.0

    summary = await handle_summarize_member_work_items(
        runtime, SummarizeMemberArgs(member="Le Thu Ha")
    )
    assert summary.status == "ok"
    assert summary.data["experiment_runs_count"] == 3
    assert summary.data["peer_review_comments_count"] == 4
