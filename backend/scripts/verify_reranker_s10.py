# scripts/verify_reranker_s10.py
"""
Standalone pre-flight CLI verifying local cross-encoder reranker loading and ranking.

Loads the configured ``Settings().reranker_model`` via ``CrossEncoderReranker``,
scores a fixed relevant-vs-irrelevant sanity pair, prints the model name and both
scores to ``stdout``, and exits with code ``0`` (valid ranking), ``1`` (load/score
failure), or ``2`` (relevant document did not outscore irrelevant document).
"""

# --- Python Standard Library ---
import sys
from typing import Final

# --- App modules ---
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.settings import Settings

_SANITY_QUERY: Final[str] = "HL7 FHIR R4 patient and encounter mapping to hospital EHR"
_RELEVANT_DOCUMENT: Final[str] = (
    "Implement HL7 FHIR R4 Patient and Encounter resource mapping for hospital EHR integration."
)
_IRRELEVANT_DOCUMENT: Final[str] = (
    "Mobile application for restaurant table reservations, seasonal menus, and waiter tipping."
)


def main() -> int:
    """
    Execute pre-flight cross-encoder verification against a fixed relevance sanity pair.

    :return: Exit code ``0`` when relevant outscores irrelevant, ``1`` on load/score error,
        or ``2`` when ranking fails.
    """
    model_name = "unknown"
    try:
        model_name = Settings().reranker_model
        reranker = CrossEncoderReranker(model_name=model_name)
        scores = reranker.score(_SANITY_QUERY, [_RELEVANT_DOCUMENT, _IRRELEVANT_DOCUMENT])
        if len(scores) != 2:
            raise RuntimeError(f"Expected 2 reranker scores, got {len(scores)}.")
    except Exception as e:
        print(f"Error: failed to verify reranker model '{model_name}': {e}", file=sys.stderr)
        return 1

    relevant_score, irrelevant_score = scores
    # Higher scores mean more relevant (scores can be negative or positive, not 0..1); the relevant text must score higher.
    if relevant_score <= irrelevant_score:
        print(
            f"Error: ranking check failed for model '{model_name}': "
            f"relevant_score={relevant_score:.4f} <= irrelevant_score={irrelevant_score:.4f}.",
            file=sys.stderr,
        )
        return 2

    print(
        f"model={model_name} relevant_score={relevant_score:.4f} irrelevant_score={irrelevant_score:.4f}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
