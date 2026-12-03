# src/aie_estimator/api/embeddings_router.py

"""
POST /api/v1/embeddings/ingest

Transactional RAG ingestion endpoint: delegates single-document duplicate
pre-checks, chunking, batch embedding, and atomic PostgreSQL + ``pgvector``
persistence to ``RagIngestService``. Returns ``409 Conflict`` with top-level
``detail`` and ``document_id`` on duplicate ``source_path`` and maps provider
or database failures to sanitized ``503``/``502``/``500`` responses.
"""

# --- Python Standard Library ---
from typing import Final

# --- Third Party Libraries ---
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from openai import APIError, RateLimitError
from opentelemetry import trace
from opentelemetry.trace import Span
import psycopg
import structlog

# --- App modules ---
from aie_estimator.dependencies import get_rag_ingest_service, get_settings
from aie_estimator.foundation.persistence.repositories.vector_store import DuplicateDocumentError
from aie_estimator.generation.rag.ingest_service import (
    IngestServiceUnavailableError,
    RagIngestService,
)
from aie_estimator.schemas.embeddings import (
    ChunkingStrategy,
    EmbeddingConflictResponse,
    EmbeddingIngestRequest,
    EmbeddingIngestResponse,
)
from aie_estimator.settings import Settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)
_TRACER: Final[trace.Tracer] = trace.get_tracer(__name__)

_DETAIL_DUPLICATE: Final[str] = "Document already ingested"
_DETAIL_RATE_LIMITED: Final[str] = "Embedding service is rate limited. Retry later."
_DETAIL_UPSTREAM_ERROR: Final[str] = "Embedding provider request failed."
_DETAIL_DATABASE_UNAVAILABLE: Final[str] = "Database service unavailable"
_DETAIL_UNEXPECTED: Final[str] = "Failed to generate embeddings."

router = APIRouter(
    prefix="/api/v1/embeddings",
    tags=["Embeddings"],
)


def _failure(
    span: Span,
    reason: str,
    strategy: ChunkingStrategy,
    status_code: int,
    detail: str,
    exc: Exception | None = None,
) -> HTTPException:
    """
    Log and trace an ingest failure, then build the sanitized HTTP error to raise.

    :param span: Active ``embeddings.ingest`` span.
    :param reason: Stable machine-readable failure reason for logs.
    :param strategy: Requested chunking strategy identifier.
    :param status_code: HTTP status returned to the client.
    :param detail: Generic client-facing message (never upstream error text).
    :param exc: Originating exception, if any.

    :return: ``HTTPException`` for the caller to raise.
    """
    if exc is None:
        log.error("embedding_ingest_failed", reason=reason, strategy=strategy)
    else:
        span.record_exception(exc)
        # Truncated message: upstream/driver errors can echo request payloads, so keep logs bounded.
        log.error(
            "embedding_ingest_failed",
            reason=reason,
            strategy=strategy,
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
    return HTTPException(status_code=status_code, detail=detail)


@router.post(
    "/ingest",
    response_model=EmbeddingIngestResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_409_CONFLICT: {
            "model": EmbeddingConflictResponse,
            "description": "Document already ingested",
        },
    },
    summary="Chunk, embed, and persist a historical budget",
    description="Chunk a historical budget, embed its chunks, and persist document and chunk rows atomically.",
)
async def ingest_embeddings(
    request: EmbeddingIngestRequest,
    service: RagIngestService = Depends(get_rag_ingest_service),
    settings: Settings = Depends(get_settings),
) -> EmbeddingIngestResponse | JSONResponse:
    """
    Chunk, embed, and atomically persist a single historical budget document.

    :param request: Validated single-document ingest request.
    :param service: Transactional ``RagIngestService`` wired via FastAPI DI.
    :param settings: Application settings providing the embedding model name.

    :return: ``EmbeddingIngestResponse`` on ``200 OK`` or ``JSONResponse`` on ``409 Conflict``.
    :raises HTTPException: 503 if DB/embedder/chunker is unavailable or rate-limited, 502 on
        upstream provider API errors, 500 on unexpected failures.
    """
    # Missing db_pool raises ConnectionError during DI resolution; server.py maps it to HTTP 503 before this body runs.
    with _TRACER.start_as_current_span("embeddings.ingest") as span:
        span.set_attribute("embeddings.source_path", request.source_path)
        span.set_attribute("embeddings.document_type", request.document_type)
        span.set_attribute("embeddings.strategy", request.strategy)
        span.set_attribute("embeddings.model", settings.embedding_model)
        span.set_attribute("embeddings.budget_id", request.content.budget_id)
        log.info(
            "embedding_ingest_started",
            source_path=request.source_path,
            document_type=request.document_type,
            strategy=request.strategy,
            budget_id=request.content.budget_id,
        )

        try:
            result = await service.ingest(request)
        except DuplicateDocumentError as e:
            span.set_attribute("embeddings.duplicate_document_id", e.document_id)
            log.info(
                "embedding_ingest_duplicate",
                source_path=request.source_path,
                document_id=e.document_id,
                strategy=request.strategy,
            )
            # JSONResponse (not HTTPException) emits top-level {"detail", "document_id"} matching s08.0 Step 4.
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={"detail": _DETAIL_DUPLICATE, "document_id": e.document_id},
            )
        except IngestServiceUnavailableError as e:
            raise _failure(
                span=span,
                reason=e.reason,
                strategy=request.strategy,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=e.detail,
            ) from e
        # RateLimitError subclasses APIError, so it must be caught first to map to 503 instead of 502.
        except RateLimitError as e:
            raise _failure(
                span=span,
                reason="rate_limited",
                strategy=request.strategy,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_DETAIL_RATE_LIMITED,
                exc=e,
            ) from e
        except APIError as e:
            raise _failure(
                span=span,
                reason="upstream_api_error",
                strategy=request.strategy,
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=_DETAIL_UPSTREAM_ERROR,
                exc=e,
            ) from e
        # Catch psycopg.Error before Exception so DB outages return 503 and still record on the span.
        except psycopg.Error as e:
            raise _failure(
                span=span,
                reason="database_error",
                strategy=request.strategy,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_DETAIL_DATABASE_UNAVAILABLE,
                exc=e,
            ) from e
        except Exception as e:
            raise _failure(
                span=span,
                reason="unexpected_error",
                strategy=request.strategy,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=_DETAIL_UNEXPECTED,
                exc=e,
            ) from e

        response = result.response
        span.set_attribute("embeddings.document_id", response.document_id)
        span.set_attribute("embeddings.chunks_created", response.chunks_created)
        span.set_attribute("embeddings.embedding_dimension", response.embedding_dimension)
        span.set_attribute("embeddings.ingestion_time_ms", response.ingestion_time_ms)
        span.set_attribute("embeddings.total_tokens", result.total_tokens)
        span.set_attribute("embeddings.estimated_cost_usd", result.estimated_cost_usd)
        log.info(
            "embedding_ingest_completed",
            source_path=request.source_path,
            document_type=request.document_type,
            strategy=request.strategy,
            **response.model_dump(),
            total_tokens=result.total_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
        )
        return response
