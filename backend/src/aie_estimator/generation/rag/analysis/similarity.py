# src/aie_estimator/generation/rag/analysis/similarity.py
"""
Pure-stdlib vector similarity helpers for the RAG analysis layer.

Computes cosine similarity using ``math.sqrt`` and Python built-ins so the
backend stays free of heavy numerical dependencies (``numpy``, ``scikit-learn``)
while preserving explicit guards for zero-norm and mismatched-dimension vectors.
"""

# --- Python Standard Library ---
from collections.abc import Sequence
import math


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """
    Compute the cosine similarity between two numeric vectors.

    Returns ``0.0`` when either vector is empty or has zero L2 norm to avoid ``ZeroDivisionError``.

    :param vector_a: First embedding vector.
    :param vector_b: Second embedding vector.

    :return: Cosine similarity in ``[-1.0, 1.0]``, or ``0.0`` for zero-norm vectors.
    :raises ValueError: If the two vectors have different lengths.
    """
    if len(vector_a) != len(vector_b):
        raise ValueError(f"Vectors must have the same length (got {len(vector_a)} and {len(vector_b)}).")

    dot = sum(x * y for x, y in zip(vector_a, vector_b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in vector_a))
    norm_b = math.sqrt(sum(y * y for y in vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def percentile(values: Sequence[float | int], percentile_rank: float) -> float:
    """
    Compute the nearest-rank percentile of a numeric sequence.

    Returns ``0.0`` when ``values`` is empty so summary stats degrade cleanly on zero-chunk results.

    :param values: Sequence of numeric values.
    :param percentile_rank: Target percentile in ``[0.0, 100.0]``.

    :return: Nearest-rank percentile value as a float, or ``0.0`` if ``values`` is empty.
    :raises ValueError: If ``percentile_rank`` is outside ``[0.0, 100.0]``.
    """
    if not 0.0 <= percentile_rank <= 100.0:
        raise ValueError(f"percentile_rank must be in [0.0, 100.0] (got {percentile_rank}).")
    if not values:
        return 0.0
    ordered = sorted(values)
    # Nearest-rank index floors (p/100)*(n-1) so thresholds always match an observed value without interpolation.
    return float(ordered[int((percentile_rank / 100.0) * (len(ordered) - 1))])
