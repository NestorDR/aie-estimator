# tests/generation/rag/test_temporal.py
"""Unit tests for pure temporal decay, cross-family date extraction, and score normalization."""

# --- Python Standard Library ---
from datetime import date
from typing import Any

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import ChunkMatch
from aie_estimator.generation.rag.temporal import (
    apply_temporal_decay,
    decay_weight,
    extract_document_date,
    normalize_base_score,
    sigmoid,
)
from aie_estimator.schemas.embeddings import DocumentType


def _make_match(
    chunk_id: int,
    *,
    document_type: DocumentType = "historical_budget",
    distance: float | None = 0.2,
    score: float | None = None,
    metadata: dict[str, Any] | None = None,
    document_metadata: dict[str, Any] | None = None,
) -> ChunkMatch:
    """Build a minimal ``ChunkMatch`` fixture for temporal helper unit tests."""
    return ChunkMatch(
        id=chunk_id,
        document_id=chunk_id,
        source_path=f"data/doc-{chunk_id}.json",
        document_type=document_type,
        document_metadata={} if document_metadata is None else document_metadata,
        chunk_type="budget_component",
        content="Sample chunk text",
        metadata={} if metadata is None else metadata,
        distance=distance,
        score=score,
    )


@pytest.mark.parametrize(
    ("document_type", "document_metadata", "chunk_metadata", "expected"),
    [
        ("historical_budget", {"year": 2025}, {"year": 2020}, date(2025, 1, 1)),
        ("historical_budget", {}, {"year": 2023}, date(2023, 1, 1)),
        ("historical_budget", {"year": True}, {"year": 2024}, None),
        ("historical_budget", {"year": "2024"}, {}, None),
        ("historical_budget", {"year": 0}, {}, None),
        ("meeting_transcript", {"meeting_date": "2019-06-01"}, {}, date(2019, 6, 1)),
        ("meeting_transcript", {}, {"meeting_date": "2024-03-20"}, date(2024, 3, 20)),
        ("meeting_transcript", {"meeting_date": "2024-99-99"}, {}, None),
        ("meeting_transcript", {}, {}, None),
        ("technical_doc", {"version": "v4.0", "year": 2020}, {}, None),
    ],
    ids=[
        "budget-document-metadata-first",
        "budget-chunk-metadata-fallback",
        "budget-rejects-bool-year",
        "budget-rejects-string-year",
        "budget-rejects-out-of-range-year",
        "transcript-document-metadata-first",
        "transcript-chunk-metadata-fallback",
        "transcript-malformed-iso-date",
        "transcript-missing-date",
        "technical-doc-always-undated",
    ],
)
def test_extract_document_date_across_families_and_edge_cases(
    document_type: DocumentType,
    document_metadata: dict[str, Any],
    chunk_metadata: dict[str, Any],
    expected: date | None,
) -> None:
    """
    GIVEN metadata across historical_budget, meeting_transcript, and technical_doc
    WHEN extract_document_date resolves the document calendar date
    THEN document_metadata takes precedence, chunk_metadata acts as fallback, and invalid/undated rows return None.

    :param document_type: Document family discriminator.
    :param document_metadata: Parent document metadata dictionary.
    :param chunk_metadata: Chunk metadata dictionary.
    :param expected: Expected extracted calendar date or None.
    """
    assert (
        extract_document_date(
            document_type,
            document_metadata=document_metadata,
            chunk_metadata=chunk_metadata,
        )
        == expected
    )


def test_decay_weight_exponential_half_life_and_boundary_cases() -> None:
    """
    GIVEN age_days and half_life_days values including exact half-life, future dates, and non-positive half-life
    WHEN decay_weight is computed
    THEN half-life halves the weight, 2019-06-01 decays to ~0.119 at 900d, and non-positive inputs return 1.0.
    """
    ref = date(2026, 12, 20)
    assert decay_weight(900, 900) == pytest.approx(0.5)
    assert decay_weight(0, 900) == pytest.approx(1.0)
    assert decay_weight(-30, 900) == pytest.approx(1.0)
    assert decay_weight(365, 0) == pytest.approx(1.0)
    assert decay_weight(365, -10) == pytest.approx(1.0)

    transcript_age = (ref - date(2019, 6, 1)).days
    assert decay_weight(transcript_age, 900) == pytest.approx(0.119, abs=0.002)


def test_sigmoid_handles_negative_and_extreme_logits_without_overflow() -> None:
    """
    GIVEN positive, zero, negative, and extreme (-1000.0 / 1000.0) logits
    WHEN sigmoid evaluates them
    THEN outputs stay strictly ordered in [0.0, 1.0] without raising OverflowError.
    """
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(-2.0) > sigmoid(-4.0) > 0.0
    assert sigmoid(-1000.0) == pytest.approx(0.0)
    assert sigmoid(1000.0) == pytest.approx(1.0)


def test_normalize_base_score_covers_all_four_paths() -> None:
    """
    GIVEN candidates across reranked, multi_type, single-type hybrid, and single-type vector modes
    WHEN normalize_base_score computes base relevance
    THEN each path applies its expected non-negative formula.
    """
    match = _make_match(1, distance=0.4, score=0.032)

    assert normalize_base_score(
        match, position=0, mode="vector", rerank_score=-2.0, multi_type=True
    ) == pytest.approx(sigmoid(-2.0))
    assert normalize_base_score(
        match, position=2, mode="vector", rerank_score=None, multi_type=True
    ) == pytest.approx(1.0 / 3.0)
    assert normalize_base_score(
        match, position=0, mode="hybrid", rerank_score=None, multi_type=False
    ) == pytest.approx(0.032)
    assert normalize_base_score(
        _make_match(2, distance=0.4, score=None), position=0, mode="hybrid", rerank_score=None, multi_type=False
    ) == pytest.approx(0.0)
    assert normalize_base_score(
        match, position=0, mode="vector", rerank_score=None, multi_type=False
    ) == pytest.approx(0.8)
    assert normalize_base_score(
        _make_match(3, distance=2.5), position=0, mode="vector", rerank_score=None, multi_type=False
    ) == pytest.approx(0.0)


def test_apply_temporal_decay_preserves_rank_with_negative_logits_and_neutral_technical_docs() -> None:
    """
    GIVEN fresh vs stale chunks with negative cross-encoder logits plus an undated technical_doc
    WHEN apply_temporal_decay runs with explicit reference_date and half_life_days=900
    THEN negative logits stay ordered without rank inversion, stale chunks are down-weighted, and technical_doc gets weight 1.0.
    """
    ref = date(2026, 12, 20)
    fresh_budget = _make_match(
        1,
        document_type="historical_budget",
        document_metadata={"year": 2025},
        distance=0.25,
    )
    stale_transcript = _make_match(
        2,
        document_type="meeting_transcript",
        document_metadata={"meeting_date": "2019-06-01"},
        distance=0.10,
    )
    undated_doc = _make_match(
        3,
        document_type="technical_doc",
        document_metadata={"version": "v4.0"},
        distance=0.30,
    )

    ordered, scores = apply_temporal_decay(
        [stale_transcript, fresh_budget, undated_doc],
        mode="vector",
        half_life_days=900,
        reference_date=ref,
        rerank_scores_by_id={1: -2.0, 2: -1.5, 3: -2.0},
    )

    # Undated technical_doc (-2.0, weight 1.0) > fresh 2025 budget (-2.0, ~0.575) > stale 2019 transcript (-1.5, ~0.119).
    assert [m.id for m in ordered] == [3, 1, 2]
    assert scores[3] == pytest.approx(sigmoid(-2.0))
    assert scores[1] > scores[2] > 0.0
    assert apply_temporal_decay([], mode="vector", half_life_days=900, reference_date=ref) == ([], {})


def test_apply_temporal_decay_preserves_upstream_order_on_exact_ties() -> None:
    """
    GIVEN two chunks with identical normalized scores and dates
    WHEN apply_temporal_decay sorts descending
    THEN upstream order is preserved deterministically.
    """
    ref = date(2026, 12, 20)
    first = _make_match(10, document_metadata={"year": 2024}, distance=0.2)
    second = _make_match(20, document_metadata={"year": 2024}, distance=0.2)

    ordered, _ = apply_temporal_decay(
        [first, second],
        mode="vector",
        half_life_days=900,
        reference_date=ref,
    )

    assert [m.id for m in ordered] == [10, 20]
