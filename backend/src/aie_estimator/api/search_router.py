# src/aie_estimator/api/search_router.py
"""
POST /api/v1/search

Semantic k-nearest-neighbor search endpoint over persisted PostgreSQL + ``pgvector``
chunks. Delegates query embedding and cosine-distance ranking to ``SemanticRetriever``
and maps unavailable dependencies, provider errors, or database failures to sanitized
``503``/``502``/``500`` responses with ``rag.search`` OTel tracing and PII-safe logs.
"""

# --- Python Standard Library ---
from typing import Final

# --- Third Party Libraries ---
from fastapi import APIRouter, Depends, HTTPException, status
from openai import APIError, RateLimitError
from opentelemetry import trace
import psycopg
import structlog

# --- App modules ---
from aie_estimator.dependencies import get_semantic_retriever, get_settings
from aie_estimator.generation.rag.retriever import (
    RetrieverUnavailableError,
    SemanticRetriever,
)
from aie_estimator.schemas.search import SearchRequest, SearchResponse
from aie_estimator.settings import Settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)
_TRACER: Final[trace.Tracer] = trace.get_tracer(__name__)

_DETAIL_RATE_LIMITED: Final[str] = "Embedding service is rate limited. Retry later."
_DETAIL_UPSTREAM_ERROR: Final[str] = "Embedding provider request failed."
_DETAIL_DATABASE_UNAVAILABLE: Final[str] = "Database service unavailable"
_DETAIL_UNEXPECTED: Final[str] = "Failed to run semantic search."

_ERROR_MAP: Final[tuple[tuple[type[Exception], str, int, str], ...]] = (
    # RateLimitError subclasses APIError, so it must precede APIError to map to 503 instead of 502.
    (RateLimitError, "rate_limited", status.HTTP_503_SERVICE_UNAVAILABLE, _DETAIL_RATE_LIMITED),
    (APIError, "upstream_api_error", status.HTTP_502_BAD_GATEWAY, _DETAIL_UPSTREAM_ERROR),
    (psycopg.Error, "database_error", status.HTTP_503_SERVICE_UNAVAILABLE, _DETAIL_DATABASE_UNAVAILABLE),
)

router = APIRouter(
    prefix="/api/v1",
    tags=["Search"],
)


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic and hybrid search over ingested chunks",
    description="Embed the query and return top-k matched chunks using vector similarity or hybrid semantic and full-text rank fusion.",
)
async def search_chunks(
    request: SearchRequest,
    retriever: SemanticRetriever = Depends(get_semantic_retriever),
    settings: Settings = Depends(get_settings),
) -> SearchResponse:
    """
    Return the top-``k`` chunks matching ``request.query`` via ``request.mode``.

    :param request: Validated search request containing ``query``, ``k``, ``mode``, and optional ``filters``.
    :param retriever: ``SemanticRetriever`` wired via FastAPI DI.
    :param settings: Application settings providing the embedding model name.

    :return: ``SearchResponse`` with ranked ``SearchResult`` items (empty list if corpus is empty).
    :raises HTTPException: 503 if DB/embedder is unavailable or rate-limited, 502 on
        upstream provider API errors, 500 on unexpected failures.
    """
    # Missing db_pool raises ConnectionError during DI resolution; server.py maps it to HTTP 503 before this body runs.
    query_length = len(request.query)
    # Treat empty `filters: {}` identically to `filters=None` so unfiltered searches skip iterative scan telemetry.
    filter_fields = request.filters.active_field_names() if request.filters is not None else ()
    filter_count = len(filter_fields)
    has_filters = filter_count > 0
    effective_iterative_scan = retriever.iterative_scan if has_filters else "off"

    with _TRACER.start_as_current_span("rag.search") as span:
        span.set_attribute("search.mode", request.mode)
        span.set_attribute("search.k", request.k)
        span.set_attribute("search.query_length", query_length)
        span.set_attribute("search.model", settings.embedding_model)
        span.set_attribute("search.ef_search", retriever.ef_search)
        span.set_attribute("search.has_filters", has_filters)
        span.set_attribute("search.filter_count", filter_count)
        span.set_attribute("search.filter_fields", filter_fields)
        span.set_attribute("search.iterative_scan", effective_iterative_scan)
        # Log query_length and structural filter fields instead of raw query text or filter values to keep logs PII-safe.
        log.info(
            "search_query_started",
            mode=request.mode,
            k=request.k,
            query_length=query_length,
            has_filters=has_filters,
            filter_count=filter_count,
            filter_fields=filter_fields,
        )

        try:
            response = await retriever.search(
                query=request.query,
                k=request.k,
                mode=request.mode,
                filters=request.filters,
                distance_threshold=request.distance_threshold,
                max_chunks_per_budget=request.max_chunks_per_budget,
            )
        except RetrieverUnavailableError as e:
            # Expected unconfigured state (OPENAI_API_KEY unset): log reason without recording an error exception on the span.
            log.error("search_query_failed", mode=request.mode, reason="embedder_unavailable", k=request.k)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e),
            ) from e
        except Exception as e:
            reason, status_code, detail = next(
                ((r, s, d) for exc_type, r, s, d in _ERROR_MAP if isinstance(e, exc_type)),
                ("unexpected_error", status.HTTP_500_INTERNAL_SERVER_ERROR, _DETAIL_UNEXPECTED),
            )
            span.record_exception(e)
            # Truncated message: upstream/driver errors can echo request payloads, so keep logs bounded.
            log.error(
                "search_query_failed",
                mode=request.mode,
                reason=reason,
                k=request.k,
                error_type=type(e).__name__,
                error=str(e)[:300],
            )
            raise HTTPException(status_code=status_code, detail=detail) from e

        span.set_attribute("search.results_count", len(response.results))
        span.set_attribute("search.time_ms", response.search_time_ms)
        span.set_attribute("search.embedding_time_ms", response.embedding_time_ms)
        span.set_attribute("search.db_time_ms", response.db_time_ms)
        span.set_attribute("search.low_confidence", response.low_confidence)
        log.info(
            "search_query_completed",
            mode=response.mode,
            k=response.k,
            results_count=len(response.results),
            search_time_ms=response.search_time_ms,
            embedding_time_ms=response.embedding_time_ms,
            db_time_ms=response.db_time_ms,
            low_confidence=response.low_confidence,
            has_filters=has_filters,
            filter_count=filter_count,
        )
        return response
