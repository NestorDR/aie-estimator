# src/aie_estimator/api/search_router.py
"""
POST /api/v1/search

Semantic k-nearest-neighbor search endpoint over persisted PostgreSQL + ``pgvector``
chunks. Delegates query embedding, cosine-distance ranking, OTel (OpenTelemetry) tracing,
and PII (Personally Identifiable Information)-safe error mapping to ``execute_search``.
"""

# --- Third Party Libraries ---
from fastapi import APIRouter, Depends, status

# --- App modules ---
from aie_estimator.api.rag.search_execution import execute_search
from aie_estimator.dependencies import (
    get_query_router,
    get_query_transformer,
    get_semantic_retriever,
    get_settings,
)
from aie_estimator.generation.rag.query_transform import QueryTransformer
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.generation.rag.router import QueryRouter
from aie_estimator.schemas.search import SearchRequest, SearchResponse
from aie_estimator.settings import Settings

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
    query_transformer: QueryTransformer | None = Depends(get_query_transformer),
    query_router: QueryRouter | None = Depends(get_query_router),
) -> SearchResponse:
    """
    Return the top-``k`` chunks matching ``request.query`` via ``request.mode``.

    :param request: Validated search request containing ``query``, ``k``, ``mode``, and optional ``filters``.
    :param retriever: ``SemanticRetriever`` wired via FastAPI DI (Dependency Injection).
    :param settings: Application settings providing embedding, routing, and query transformation defaults.
    :param query_transformer: Optional ``QueryTransformer`` wired via FastAPI DI (``None`` without chat LLM keys).
    :param query_router: Optional ``QueryRouter`` wired via FastAPI DI (``None`` without chat LLM keys).

    :return: ``SearchResponse`` with ranked ``SearchResult`` items (empty list if corpus is empty).
    :raises HTTPException: 503 if DB/embedder is unavailable or rate-limited, 502 on
        upstream provider API errors, 500 on unexpected failures.
    """
    return await execute_search(
        request=request,
        retriever=retriever,
        settings=settings,
        query_transformer=query_transformer,
        query_router=query_router,
    )
