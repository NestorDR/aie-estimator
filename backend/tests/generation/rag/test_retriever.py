# tests/generation/rag/test_retriever.py
"""Unit tests for ``SemanticRetriever`` orchestration, ranking mapping, and unavailability."""

# --- Python Standard Library ---
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkMatch,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.retriever import RetrieverUnavailableError, SemanticRetriever
from aie_estimator.schemas.search import SearchFilters


@pytest.mark.anyio
async def test_semantic_retriever_embeds_query_and_maps_ranked_matches() -> None:
    """
    GIVEN a configured OpenAIEmbedder and VectorStoreRepository returning two ChunkMatch rows
    WHEN SemanticRetriever.search is awaited
    THEN embed_one and search_by_cosine_distance are called and ChunkMatch rows map to SearchResult.
    """
    query_vec = [0.1] * EMBEDDING_DIMENSIONS
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_one = AsyncMock(return_value=query_vec)

    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(
        return_value=[
            ChunkMatch(
                id=12,
                document_id=3,
                chunk_type="budget_component",
                content="OAuth2 backend service",
                metadata={"strategy": "structural"},
                distance=0.15,
            ),
            ChunkMatch(
                id=19,
                document_id=4,
                chunk_type="budget_segment",
                content="REST API gateway",
                metadata={"strategy": "recursive"},
                distance=0.42,
            ),
        ]
    )

    retriever = SemanticRetriever(repository=repository, embedder=embedder)
    response = await retriever.search(query="OAuth2 API", k=5)

    embedder.embed_one.assert_awaited_once_with("OAuth2 API")
    repository.search_by_cosine_distance.assert_awaited_once_with(
        query_vec,
        k=5,
        filters=None,
        iterative_scan="strict_order",
    )
    assert response.query == "OAuth2 API"
    assert response.k == 5
    assert response.search_time_ms >= 0
    assert [r.chunk_id for r in response.results] == [12, 19]
    assert response.results[0].distance == pytest.approx(0.15)


@pytest.mark.anyio
async def test_semantic_retriever_returns_empty_results_for_empty_corpus() -> None:
    """
    GIVEN a VectorStoreRepository returning an empty list
    WHEN SemanticRetriever.search is awaited
    THEN SearchResponse has results == [].
    """
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_one = AsyncMock(return_value=[0.0] * EMBEDDING_DIMENSIONS)
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(return_value=[])

    retriever = SemanticRetriever(repository=repository, embedder=embedder)
    response = await retriever.search(query="anything", k=3)

    assert response.results == []


@pytest.mark.anyio
async def test_semantic_retriever_raises_when_embedder_is_none() -> None:
    """
    GIVEN a SemanticRetriever initialized with embedder=None
    WHEN SemanticRetriever.search is awaited
    THEN RetrieverUnavailableError is raised without querying the repository.
    """
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock()
    retriever = SemanticRetriever(repository=repository, embedder=None)

    with pytest.raises(RetrieverUnavailableError, match=r"not available"):
        await retriever.search(query="OAuth2", k=5)

    repository.search_by_cosine_distance.assert_not_called()


@pytest.mark.anyio
async def test_semantic_retriever_forwards_filters_and_iterative_scan() -> None:
    """
    GIVEN SearchFilters and a configured iterative_scan mode
    WHEN SemanticRetriever.search is awaited
    THEN filters and iterative_scan are forwarded to VectorStoreRepository.search_by_cosine_distance.
    """
    query_vec = [0.2] * EMBEDDING_DIMENSIONS
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_one = AsyncMock(return_value=query_vec)
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(return_value=[])
    filters = SearchFilters(client_sector="finance", year_min=2024, year_max=2024)

    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        iterative_scan="relaxed_order",
    )
    assert retriever.iterative_scan == "relaxed_order"
    response = await retriever.search(query="Banking API", k=3, filters=filters)

    assert response.results == []
    repository.search_by_cosine_distance.assert_awaited_once_with(
        query_vec,
        k=3,
        filters=filters,
        iterative_scan="relaxed_order",
    )
