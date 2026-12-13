# src/aie_estimator/api/rag_estimate_router.py
"""
POST /api/v1/estimate/from-transcript

Authenticated, rate-limited, and retry-safe RAG estimation endpoint turning raw client
transcripts into citation-verified, hours-based ``Estimate`` outputs. Maps missing
credentials, idempotency conflicts, retrieval unavailability, and LLM pipeline errors
to sanitized HTTP ``503``/``409``/``502``/``422`` responses.
"""

# --- Third Party Libraries ---
from fastapi import APIRouter, Depends, HTTPException, status
from openai import APIError, RateLimitError

# --- App modules ---
from aie_estimator.api.rag.security import require_estimate_key
from aie_estimator.dependencies import (
    get_rag_estimator,
    require_estimate_rate_limit,
)
from aie_estimator.generation.rag.estimator import RagEstimator, RagGenerationError
from aie_estimator.generation.rag.idempotency import IdempotencyConflictError
from aie_estimator.generation.rag.query_reformulator import QueryReformulationError
from aie_estimator.generation.rag.retriever import RetrieverUnavailableError
from aie_estimator.schemas.rag_estimation import Estimate, EstimateFromTranscriptRequest

router = APIRouter(
    prefix="/api/v1/estimate",
    tags=["RAG Estimation"],
)


@router.post(
    "/from-transcript",
    response_model=Estimate,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_estimate_key), Depends(require_estimate_rate_limit)],
    summary="Generate a grounded effort estimate from a client transcript",
    description="Authenticate with an estimation API key and produce a citation-checked hours-based estimate from a raw client transcript.",
)
async def estimate_from_transcript(
    request: EstimateFromTranscriptRequest,
    estimator: RagEstimator | None = Depends(get_rag_estimator),
) -> Estimate:
    """
    Run the 5-stage grounded RAG estimation pipeline for ``request.transcript``.

    :param request: Validated transcript estimation payload with optional ``idempotency_key``.
    :param estimator: Optional ``RagEstimator`` wired via FastAPI DI (Dependency Injection) (``None`` when chat LLM credentials are unset).

    :return: Grounded and citation-checked ``Estimate`` instance.
    :raises HTTPException: 503 when estimator/embedder is unconfigured or embedding service is rate-limited,
        409 on idempotency transcript mismatch, 502 on embedding API or reformulation/generation failure,
        or 422 on invalid input.
    """
    if estimator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG estimation service is not configured.",
        )

    try:
        return await estimator.estimate_from_transcript(
            request.transcript,
            k=request.k,
            mode=request.mode,
            idempotency_key=request.idempotency_key,
        )
    except IdempotencyConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency key was already used with a different transcript.",
        ) from e
    except RetrieverUnavailableError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        ) from e
    # RateLimitError subclasses APIError, so it must be caught before APIError to map to 503 instead of 502.
    except RateLimitError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding service is rate limited. Retry later.",
        ) from e
    except APIError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider request failed.",
        ) from e
    except (QueryReformulationError, RagGenerationError) as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to produce an estimate.",
        ) from e
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        ) from e
