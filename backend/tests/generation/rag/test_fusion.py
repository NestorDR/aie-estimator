# tests/generation/rag/test_fusion.py
"""Unit tests for pure synchronous ``reciprocal_rank_fusion`` and ``round_robin_merge`` helpers."""

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.rag.fusion import reciprocal_rank_fusion, round_robin_merge


def test_reciprocal_rank_fusion_rewards_consensus_and_breaks_ties_deterministically() -> None:
    """
    GIVEN rankings where chunk 20 appears across three lists at rank 1 and chunk 10 appears once at rank 0
    WHEN reciprocal_rank_fusion runs with k=60
    THEN consensus chunk 20 outranks single-hit chunk 10, intra-ranking duplicates count once, and ties break by ascending ID.
    """
    rankings = [
        [10, 20, 20, 30],  # Duplicate 20 at rank 2 must be ignored.
        [40, 20],
        [50, 20],
    ]
    fused = reciprocal_rank_fusion(rankings, k=60)

    # Chunk 20 appears at rank 1 in all three lists: 3 * (1 / 61) > chunk 10 at rank 0 once: 1 / 60.
    # Chunks 40 and 50 both appear once at rank 0, so tie breaks by ascending chunk_id (40 before 50).
    assert fused == [20, 10, 40, 50, 30]


def test_reciprocal_rank_fusion_handles_empty_inputs_and_validates_k() -> None:
    """
    GIVEN empty rankings or non-positive k
    WHEN reciprocal_rank_fusion is called
    THEN empty rankings return [] and k <= 0 raises ValueError.
    """
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []

    with pytest.raises(ValueError, match=r"positive integer"):
        reciprocal_rank_fusion([[1, 2]], k=0)
    with pytest.raises(ValueError, match=r"positive integer"):
        reciprocal_rank_fusion([[1, 2]], k=-5)


def test_round_robin_merge_interleaves_topics_and_deduplicates_first_seen() -> None:
    """
    GIVEN unequal ranked lists from independent sub-queries containing overlapping items
    WHEN round_robin_merge runs with a key extractor
    THEN rank-0 items from every non-empty list precede rank-1 items and duplicates are dropped on first sight.
    """
    ranked_lists = [
        [{"id": 1, "src": "q1"}, {"id": 2, "src": "q1"}, {"id": 3, "src": "q1"}],
        [{"id": 2, "src": "q2"}, {"id": 4, "src": "q2"}],
        [],
        [{"id": 5, "src": "q4"}],
    ]
    merged = round_robin_merge(ranked_lists, key=lambda item: item["id"])

    # Column 0: 1 (q1), 2 (q2), 5 (q4); Column 1: 2 (q1, already seen from q2 -> skipped), 4 (q2); Column 2: 3 (q1).
    assert merged == [
        {"id": 1, "src": "q1"},
        {"id": 2, "src": "q2"},
        {"id": 5, "src": "q4"},
        {"id": 4, "src": "q2"},
        {"id": 3, "src": "q1"},
    ]


def test_round_robin_merge_handles_empty_inputs() -> None:
    """
    GIVEN empty outer or inner ranked lists
    WHEN round_robin_merge is called
    THEN an empty list is returned.
    """
    assert round_robin_merge([], key=lambda x: x) == []
    assert round_robin_merge([[], []], key=lambda x: x) == []
