from ai.agents.rag.capabilities.retrieval.selection import (
    RetrievalSelectionPolicy,
    select_ranked_passages,
)
from ai.shared.contracts.knowledge_ports import RankedPassage


def _passage(index: int, score: float) -> RankedPassage:
    return RankedPassage(
        source_id="doc",
        source_type="paper",
        content=f"passage {index}",
        rerank_score=score,
        retrieval_score=score,
        chunk_index=index,
    )


def test_selection_policy_applies_absolute_and_relative_floors() -> None:
    result = select_ranked_passages(
        [_passage(0, 0.90), _passage(1, 0.50), _passage(2, 0.20), _passage(3, 0.04)],
        RetrievalSelectionPolicy(absolute_floor=0.05, relative_ratio=0.45, max_items=8),
    )

    assert [item.chunk_index for item in result.ranked_desc] == [0, 1]
    assert [item.chunk_index for item in result.repacked] == [0, 1]
    assert result.dropped_below_absolute == 1
    assert result.dropped_below_relative == 1


def test_selection_policy_never_rescues_passages_below_absolute_floor() -> None:
    result = select_ranked_passages(
        [_passage(0, 0.04), _passage(1, 0.03)],
        RetrievalSelectionPolicy(absolute_floor=0.05, relative_ratio=0.0, max_items=4, min_keep=2),
    )

    assert result.ranked_desc == ()
    assert result.repacked == ()
    assert result.dropped_below_absolute == 2


def test_default_selection_is_ranked_top_k_without_score_gate() -> None:
    result = select_ranked_passages(
        [_passage(0, 0.04), _passage(1, 0.01), _passage(2, 0.0)],
        RetrievalSelectionPolicy(max_items=2),
    )

    assert [item.chunk_index for item in result.ranked_desc] == [0, 1]
    assert result.dropped_below_absolute == 0
    assert result.dropped_below_relative == 0
