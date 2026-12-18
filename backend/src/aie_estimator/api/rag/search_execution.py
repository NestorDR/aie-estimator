# src/aie_estimator/api/rag/search_execution.py
"""
Shared RAG chunk-search execution helper with OTel (OpenTelemetry) tracing and sanitized error mapping.

Used by both ``POST /api/v1/search`` and ``POST /api/v1/retrieval/search`` so telemetry,
PII (Personally Identifiable Information)-safe logging, and upstream failure mapping stay
identical without duplicating router logic.
"""

# --- Python Standard Library ---
from typing import Final

# --- Third Party Libraries ---
from fastapi import HTTPException, status
from openai import APIError, RateLimitError
from opentelemetry import trace
import psycopg
import structlog

# --- App modules ---
from aie_estimator.generation.rag.query_transform import QueryTransformer
from aie_estimator.generation.rag.retriever import (
    RetrieverUnavailableError,
    SemanticRetriever,
)
from aie_estimator.schemas.search import (
    FusionStrategy,
    SearchRequest,
    SearchResponse,
    TransformStrategy,
)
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


async def _run_search(
    *,
    request: SearchRequest,
    retriever: SemanticRetriever,
    effective_transform: bool,
    query_transformer: QueryTransformer | None,
) -> tuple[SearchResponse, str]:
    """
    Optionally transform ``request.query``, dispatch single or fused multi-query retrieval, and normalize the response.

    :param request: Validated search request payload.
    :param retriever: ``SemanticRetriever`` bound to the vector store.
    :param effective_transform: Resolved boolean indicating whether query transformation is active.
    :param query_transformer: Optional ``QueryTransformer`` (``None`` when chat LLM keys are unconfigured).

    :return: Tuple of normalized ``SearchResponse`` and ``fusion_strategy`` telemetry label.
    """
    transform_technique: TransformStrategy = "passthrough"
    sub_queries: list[str] = []
    transform_time_ms = 0
    fusion_strategy = "none"

    if effective_transform and query_transformer is None:
        # Search only needs embeddings + PostgreSQL, so missing chat LLM keys fail open to single-query search.
        log.warning("query_transform_skipped", reason="credentials_unconfigured")
    elif effective_transform and query_transformer is not None:
        transform_result = await query_transformer.transform(request.query)
        transform_technique = transform_result.technique
        transform_time_ms = transform_result.transform_time_ms
        if transform_technique != "passthrough":
            sub_queries = transform_result.sub_queries

    if sub_queries:
        fusion: FusionStrategy = "rrf" if transform_technique == "expansion" else "round_robin"
        fusion_strategy = fusion if len(sub_queries) > 1 else "none"
        # Pass request.query as rerank_query so cross-encoder scores reflect the caller's original wording rather than sub-queries.
        response = await retriever.search_by_queries(
            sub_queries,
            k=request.k,
            mode=request.mode,
            filters=request.filters,
            distance_threshold=request.distance_threshold,
            max_chunks_per_budget=request.max_chunks_per_budget,
            rerank=request.rerank,
            fusion=fusion,
            rerank_query=request.query,
        )
    else:
        response = await retriever.search(
            query=request.query,
            k=request.k,
            mode=request.mode,
            filters=request.filters,
            distance_threshold=request.distance_threshold,
            max_chunks_per_budget=request.max_chunks_per_budget,
            rerank=request.rerank,
        )

    if transform_time_ms == 0 and not sub_queries and response.query == request.query:
        return response, fusion_strategy

    # Normalize query back to caller text (including single-subquery delegation) and include transform latency.
    normalized = response.model_copy(
        update={
            "query": request.query,
            "transform_technique_used": transform_technique,
            "sub_queries": sub_queries,
            "transform_time_ms": transform_time_ms,
            "search_time_ms": response.search_time_ms + transform_time_ms,
        }
    )
    return normalized, fusion_strategy


async def execute_search(
    request: SearchRequest,
    retriever: SemanticRetriever,
    settings: Settings,
    query_transformer: QueryTransformer | None = None,
) -> SearchResponse:
    """
    Execute semantic or hybrid chunk retrieval with ``rag.search`` tracing and sanitized HTTP errors.

    :param request: Validated search request containing ``query``, ``k``, ``mode``, and optional ``filters``.
    :param retriever: ``SemanticRetriever`` wired via FastAPI DI (Dependency Injection).
    :param settings: Application settings providing embedding and query transformation defaults.
    :param query_transformer: Optional ``QueryTransformer`` (``None`` when chat LLM keys are unconfigured).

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
    effective_rerank = retriever.reranker_enabled if request.rerank is None else request.rerank
    effective_transform = settings.query_transform_enabled if request.transform is None else request.transform

    with _TRACER.start_as_current_span("rag.search") as span:
        span.set_attribute("search.mode", request.mode)
        span.set_attribute("search.k", request.k)
        span.set_attribute("search.rerank", effective_rerank)
        span.set_attribute("search.transform", effective_transform)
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
            rerank=effective_rerank,
            transform=effective_transform,
            query_length=query_length,
            has_filters=has_filters,
            filter_count=filter_count,
            filter_fields=filter_fields,
        )

        try:
            response, fusion_strategy = await _run_search(
                request=request,
                retriever=retriever,
                effective_transform=effective_transform,
                query_transformer=query_transformer,
            )
        except RetrieverUnavailableError as e:
            # Expected unconfigured state (OPENAI_API_KEY or reranker unset): log reason without recording a span exception.
            log.error("search_query_failed", mode=request.mode, reason=e.reason, k=request.k)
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

        span.set_attribute("search.transform_technique", response.transform_technique_used)
        span.set_attribute("search.sub_query_count", len(response.sub_queries))
        span.set_attribute("search.transform_time_ms", response.transform_time_ms)
        span.set_attribute("search.fusion_strategy", fusion_strategy)
        span.set_attribute("search.results_count", len(response.results))
        span.set_attribute("search.time_ms", response.search_time_ms)
        span.set_attribute("search.embedding_time_ms", response.embedding_time_ms)
        span.set_attribute("search.db_time_ms", response.db_time_ms)
        span.set_attribute("search.rerank_time_ms", response.rerank_time_ms)
        span.set_attribute("search.low_confidence", response.low_confidence)
        log.info(
            "search_query_completed",
            mode=response.mode,
            k=response.k,
            rerank=effective_rerank,
            transform=effective_transform,
            transform_technique_used=response.transform_technique_used,
            sub_query_count=len(response.sub_queries),
            transform_time_ms=response.transform_time_ms,
            fusion_strategy=fusion_strategy,
            results_count=len(response.results),
            search_time_ms=response.search_time_ms,
            embedding_time_ms=response.embedding_time_ms,
            db_time_ms=response.db_time_ms,
            rerank_time_ms=response.rerank_time_ms,
            low_confidence=response.low_confidence,
            has_filters=has_filters,
            filter_count=filter_count,
        )
        return response
