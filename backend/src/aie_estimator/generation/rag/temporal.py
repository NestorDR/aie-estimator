# src/aie_estimator/generation/rag/temporal.py
"""
Pure temporal recency weighting and score normalization helpers for RAG retrieval.

Keeps date parsing, exponential half-life decay, and non-negative score normalization
free of I/O and wall-clock calls (``date.today()``) so ranking behavior stays
deterministic in unit tests and evaluation runs via explicit ``reference_date``.
"""

# --- Python Standard Library ---
from contextlib import suppress
from datetime import date
import math
from typing import Any

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import ChunkMatch
from aie_estimator.schemas.embeddings import DocumentType
from aie_estimator.schemas.search import SearchMode


def extract_document_date(
    document_type: DocumentType,
    *,
    document_metadata: dict[str, Any],
    chunk_metadata: dict[str, Any],
) -> date | None:
    """
    Extract a conservative calendar date for a chunk across document families.

    Checks parent ``document_metadata`` first (where fields like ``meeting_date`` live)
    before falling back to ``chunk_metadata``. Undated ``technical_doc`` rows and
    missing or malformed metadata return ``None`` so they receive neutral weight ``1.0``.

    :param document_type: Document family discriminator.
    :param document_metadata: Parent document JSONB metadata dictionary.
    :param chunk_metadata: Chunk-level JSONB metadata dictionary.

    :return: Extracted calendar ``date``, or ``None`` when undated or invalid.
    """
    if document_type == "historical_budget":
        raw_year = document_metadata.get("year")
        if raw_year is None:
            raw_year = chunk_metadata.get("year")
        # Reject booleans because bool subclasses int in Python (True == 1).
        if isinstance(raw_year, int) and not isinstance(raw_year, bool):
            with suppress(ValueError):
                return date(raw_year, 1, 1)
        return None

    if document_type == "meeting_transcript":
        raw_date = document_metadata.get("meeting_date")
        if raw_date is None:
            raw_date = chunk_metadata.get("meeting_date")
        if isinstance(raw_date, str) and raw_date.strip():
            with suppress(ValueError):
                return date.fromisoformat(raw_date.strip())
        return None

    return None


def decay_weight(age_days: float, half_life_days: float) -> float:
    """
    Compute exponential recency weight ``0.5 ** (age_days / half_life_days)``.

    :param age_days: Elapsed days between document date and reference date.
    :param half_life_days: Half-life in days controlling decay rate.

    :return: Multiplier in ``(0.0, 1.0]`` (``1.0`` for future dates or non-positive half-life).
    """
    if half_life_days <= 0.0 or age_days <= 0.0:
        return 1.0
    return 0.5 ** (age_days / half_life_days)


def sigmoid(value: float) -> float:
    """
    Compute a numerically stable two-branch logistic sigmoid mapping any float into ``(0.0, 1.0)``.

    :param value: Raw relevance number (for example, a cross-encoder score that can be negative).

    :return: Probability-like value in ``[0.0, 1.0]`` without ``OverflowError`` on large negative inputs.
    """
    # Splitting on sign prevents math.exp(-value) overflow when value is a large negative number like -1000.0.
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def normalize_base_score(
    match: ChunkMatch,
    *,
    position: int,
    mode: SearchMode,
    rerank_score: float | None,
    multi_type: bool,
) -> float:
    """
    Normalize a candidate chunk's relevance score to a non-negative base score before temporal decay.

    :param match: Candidate chunk returned by retrieval or fusion.
    :param position: Zero-based rank index of ``match`` in the input list.
    :param mode: Active retrieval mode (``"vector"`` or ``"hybrid"``).
    :param rerank_score: Optional cross-encoder score for ``match``.
    :param multi_type: True when ``matches`` came from merging multiple document-type pools.

    :return: Non-negative relevance score suitable for multiplication by ``decay_weight``.
    """
    if rerank_score is not None:
        return sigmoid(rerank_score)
    # Multi-type round-robin merges combine separate family queries whose raw distances or RRF scores are not comparable.
    if multi_type:
        return 1.0 / (position + 1)
    if mode == "hybrid":
        return match.score if match.score is not None and match.score > 0.0 else 0.0
    clamped_distance = min(max(match.distance if match.distance is not None else 2.0, 0.0), 2.0)
    return 1.0 - clamped_distance / 2.0


def apply_temporal_decay(
    matches: list[ChunkMatch],
    *,
    mode: SearchMode,
    half_life_days: float,
    reference_date: date,
    rerank_scores_by_id: dict[int, float] | None = None,
    multi_type: bool = False,
) -> tuple[list[ChunkMatch], dict[int, float]]:
    """
    Multiply normalized candidate relevance scores by exponential recency weights and sort descending.

    :param matches: Candidate chunks in upstream ranked order.
    :param mode: Active retrieval mode (``"vector"`` or ``"hybrid"``).
    :param half_life_days: Exponential half-life in days.
    :param reference_date: Explicit calendar date used to compute chunk age in days.
    :param rerank_scores_by_id: Optional mapping from ``chunk_id`` to cross-encoder relevance score.
    :param multi_type: True when candidates were merged round-robin across multiple document types.

    :return: Tuple of ``(ordered_matches, final_scores_by_id)`` preserving upstream rank on ties.
    """
    if not matches:
        return [], {}

    scored: list[tuple[ChunkMatch, float]] = []
    for position, match in enumerate(matches):
        rerank_score = rerank_scores_by_id.get(match.id) if rerank_scores_by_id is not None else None
        base_score = normalize_base_score(
            match,
            position=position,
            mode=mode,
            rerank_score=rerank_score,
            multi_type=multi_type,
        )
        doc_date = extract_document_date(
            match.document_type,
            document_metadata=match.document_metadata,
            chunk_metadata=match.metadata,
        )
        weight = 1.0 if doc_date is None else decay_weight((reference_date - doc_date).days, half_life_days)
        scored.append((match, base_score * weight))

    # Timsort preserves original upstream order whenever two candidates have identical final_score.
    scored.sort(key=lambda pair: -pair[1])
    ordered_matches = [match for match, _ in scored]
    final_scores_by_id = {match.id: final_score for match, final_score in scored}
    return ordered_matches, final_scores_by_id
