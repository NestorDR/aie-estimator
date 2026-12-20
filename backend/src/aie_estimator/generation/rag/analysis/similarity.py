# src/aie_estimator/generation/rag/analysis/similarity.py
"""
Pure-stdlib vector similarity helpers for the RAG analysis layer.

Computes cosine similarity using ``math.sqrt`` and Python built-ins so the
backend stays free of heavy numerical dependencies (``numpy``, ``scikit-learn``)
while preserving explicit guards for zero-norm and mismatched-dimension vectors.
"""

# --- Python Standard Library ---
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


def percentile(values: list[int | float], percentile_rank: float) -> float:
    """
    Find the cutoff value in a list of numbers that leaves a given percentage of items at or below it.

    Sorts the numbers from smallest to largest and picks the real value at that percentage mark
    (returns ``0.0`` when the list is empty).

    :param values: List of numbers.
    :param percentile_rank: Percentage cutoff between ``0.0`` and ``100.0`` used to calculate the 
                            cutoff value (for example, p95 latency or a chunk split threshold).

    :return: Cutoff value from the list as a float, or ``0.0`` when the list is empty.
    :raises ValueError: If the percentage cutoff is outside ``0.0``..``100.0``.
    """
    if not 0.0 <= percentile_rank <= 100.0:
        raise ValueError(f"percentile_rank must be in [0.0, 100.0] (got {percentile_rank}).")
    if not values:
        return 0.0
    
    # Sort the values from smallest to largest in a list.
    ordered: list[int | float] = sorted(values)

    # Find the position that leaves percentile_rank % of values to its left,
    # and return that last value at or below the mark as the threshold.
    index: int = int((percentile_rank / 100.0) * (len(ordered) - 1))
    return float(ordered[index])
