# src/aie_estimator/api/retrieval_router.py
"""
POST /api/v1/retrieval/search

Authenticated, rate-limited chunk retrieval endpoint isolated from RAG LLM generation.
Requires ``RETRIEVAL_API_KEY`` via ``X-API-Key`` and enforces the retrieval per-key
rate limit before delegating to the shared ``execute_search`` helper.
"""

# --- Third Party Libraries ---
from fastapi import APIRouter, Depends, status

# --- App modules ---
from aie_estimator.api.rag.search_execution import execute_search
from aie_estimator.api.rag.security import require_retrieval_key
from aie_estimator.dependencies import (
    get_query_router,
    get_query_transformer,
    get_semantic_retriever,
    get_settings,
    require_retrieval_rate_limit,
)
from aie_estimator.generation.rag.query_transform import QueryTransformer
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.generation.rag.router import QueryRouter
from aie_estimator.schemas.search import SearchRequest, SearchResponse
from aie_estimator.settings import Settings

router = APIRouter(
    prefix="/api/v1/retrieval",
    tags=["Retrieval"],
)


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_retrieval_key), Depends(require_retrieval_rate_limit)],
    summary="Authenticated semantic and hybrid chunk retrieval",
    description="Authenticate with a retrieval API key and return top-k matched chunks across document types.",
)
async def search_retrieval_chunks(
    request: SearchRequest,
    retriever: SemanticRetriever = Depends(get_semantic_retriever),
    settings: Settings = Depends(get_settings),
    query_transformer: QueryTransformer | None = Depends(get_query_transformer),
    query_router: QueryRouter | None = Depends(get_query_router),
) -> SearchResponse:
    """
    Execute authenticated semantic or hybrid chunk retrieval for ``request``.

    :param request: Validated search request payload.
    :param retriever: ``SemanticRetriever`` wired via FastAPI DI (Dependency Injection).
    :param settings: Application settings providing embedding, routing, and query transformation defaults.
    :param query_transformer: Optional ``QueryTransformer`` wired via FastAPI DI (``None`` without chat LLM keys).
    :param query_router: Optional ``QueryRouter`` wired via FastAPI DI (``None`` without chat LLM keys).

    :return: ``SearchResponse`` with ranked ``SearchResult`` items and timing metrics.
    :raises HTTPException: 401 on invalid/missing key, 429 when rate-limited, 503/502/500 on downstream failures.
    """
    return await execute_search(
        request=request,
        retriever=retriever,
        settings=settings,
        query_transformer=query_transformer,
        query_router=query_router,
    )
