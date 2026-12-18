# src/aie_estimator/generation/rag/fusion.py
"""
Pure synchronous multi-query rank fusion helpers for RAG (Retrieval-Augmented Generation) retrieval.

Separates consensus-oriented RRF (Reciprocal Rank Fusion, for ``expansion`` variants
of one intent) from coverage-oriented round-robin interleaving (for independent
sub-topics produced by ``decomposition`` or ``QueryReformulator``).
"""

# --- Python Standard Library ---
from collections import defaultdict
from collections.abc import Callable, Hashable

# --- App modules ---
from aie_estimator.settings import DEFAULT_RETRIEVAL_RRF_K


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    *,
    k: int = DEFAULT_RETRIEVAL_RRF_K,
) -> list[int]:
    """
    Combine multiple ranked ``chunk_id`` lists using 0-based Reciprocal Rank Fusion.

    Each distinct ``chunk_id`` contributes ``1.0 / (k + position)`` at most once per
    ranking (at its earliest position), rewarding chunks that appear consistently high
    across multiple query variants.

    :param rankings: Ordered lists of ``chunk_id`` values, one list per query variant.
    :param k: Positive smoothing constant preventing rank-0 spikes from dominating.

    :return: Ranked ``chunk_id`` list sorted by descending RRF score then ascending ``chunk_id``.
    :raises ValueError: If ``k <= 0``.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        # Count each chunk_id at most once per ranking at its earliest position so intra-list duplicates cannot inflate score.
        # Uses 0-based positions purely for multi-query ordering without changing PostgreSQL's ChunkMatch.score.
        seen_in_ranking: set[int] = set()
        for position, chunk_id in enumerate(ranking):
            if chunk_id in seen_in_ranking:
                continue
            seen_in_ranking.add(chunk_id)
            scores[chunk_id] += 1.0 / (k + position)

    return [chunk_id for chunk_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


def round_robin_merge[T](
    ranked_lists: list[list[T]],
    *,
    key: Callable[[T], Hashable],
) -> list[T]:
    """
    Interleave ranked candidate lists position-by-position while preserving first-seen uniqueness.

    Traverses rank 0 across all lists before rank 1 so every decomposed topic receives
    top-slot representation instead of letting one high-scoring topic crowd out others.

    :param ranked_lists: Ordered candidate lists from independent sub-queries.
    :param key: Function extracting a hashable deduplication key from each candidate item.

    :return: Deduplicated list interleaved position-by-position across ``ranked_lists``.
    """
    if not ranked_lists:
        return []

    merged: list[T] = []
    seen_keys: set[Hashable] = set()
    max_len = max(len(ranking) for ranking in ranked_lists)
    for position in range(max_len):
        for ranking in ranked_lists:
            if position >= len(ranking):
                continue
            item = ranking[position]
            item_key = key(item)
            if item_key in seen_keys:
                continue
            seen_keys.add(item_key)
            merged.append(item)

    return merged
