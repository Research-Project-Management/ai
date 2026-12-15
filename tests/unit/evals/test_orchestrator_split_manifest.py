from evals.orchestrator.contracts import OrchestratorCase
from evals.orchestrator.split_manifest import build_split_manifest


def _case(case_id: str, request: str) -> OrchestratorCase:
    return OrchestratorCase(
        case_id=case_id,
        user_request=request,
        expected_intent="research",
        expected_domains=("library",),
        expected_topology="single",
        expected_agents=("library_agent",),
        expected_stages=(("library_agent",),),
    )


def test_split_manifest_keeps_duplicate_requests_in_one_split() -> None:
    payload = build_split_manifest(
        (
            _case("a", "Find papers about RAG"),
            _case("b", "  FIND   PAPERS about rag "),
            _case("c", "Compare two papers"),
            _case("d", "Create a project task"),
        ),
        dataset="test",
        revision="r1",
        seed=7,
    )
    split_for = {
        item["case_id"]: split
        for split, items in payload["splits"].items()
        for item in items
    }
    assert split_for["a"] == split_for["b"]
    assert payload["case_count"] == 4
    assert payload["leakage_checks"] == {
        "unique_case_ids": True,
        "disjoint_request_hashes": True,
        "raw_user_text_stored": False,
    }
