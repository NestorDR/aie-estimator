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


def _make_retriever_doubles(
    *,
    query_vec: list[float] | None = None,
    cosine_matches: list[ChunkMatch] | None = None,
    hybrid_matches: list[ChunkMatch] | None = None,
) -> tuple[MagicMock, MagicMock]:
    """Build mocked ``OpenAIEmbedder`` and ``VectorStoreRepository`` collaborators for retriever unit tests."""
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_one = AsyncMock(
        return_value=[0.0] * EMBEDDING_DIMENSIONS if query_vec is None else query_vec
    )
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(
        return_value=[] if cosine_matches is None else cosine_matches
    )
    repository.search_hybrid = AsyncMock(
        return_value=[] if hybrid_matches is None else hybrid_matches
    )
    return embedder, repository


@pytest.mark.anyio
async def test_semantic_retriever_embeds_query_and_maps_ranked_matches() -> None:
    """
    GIVEN a configured OpenAIEmbedder and VectorStoreRepository returning two ChunkMatch rows
    WHEN SemanticRetriever.search is awaited
    THEN embed_one and search_by_cosine_distance are called and ChunkMatch rows map to SearchResult.
    """
    query_vec = [0.1] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(
        query_vec=query_vec,
        cosine_matches=[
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
        ],
    )

    retriever = SemanticRetriever(repository=repository, embedder=embedder)
    response = await retriever.search(query="OAuth2 API", k=5)

    embedder.embed_one.assert_awaited_once_with("OAuth2 API")
    repository.search_by_cosine_distance.assert_awaited_once_with(
        query_vec,
        k=5,
        filters=None,
        iterative_scan="strict_order",
        ef_search=40,
    )
    assert response.query == "OAuth2 API"
    assert response.k == 5
    assert response.mode == "vector"
    assert response.search_time_ms >= 0
    assert [r.chunk_id for r in response.results] == [12, 19]
    assert response.results[0].distance == pytest.approx(0.15)
    assert response.results[0].score is None


@pytest.mark.anyio
async def test_semantic_retriever_returns_empty_results_for_empty_corpus() -> None:
    """
    GIVEN a VectorStoreRepository returning an empty list
    WHEN SemanticRetriever.search is awaited
    THEN SearchResponse has results == [].
    """
    embedder, repository = _make_retriever_doubles()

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
    _, repository = _make_retriever_doubles()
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
    embedder, repository = _make_retriever_doubles(query_vec=query_vec)
    filters = SearchFilters(client_sector="finance", year_min=2024, year_max=2024)

    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        iterative_scan="relaxed_order",
        ef_search=100,
    )
    assert retriever.iterative_scan == "relaxed_order"
    assert retriever.ef_search == 100
    response = await retriever.search(query="Banking API", k=3, filters=filters)

    assert response.results == []
    repository.search_by_cosine_distance.assert_awaited_once_with(
        query_vec,
        k=3,
        filters=filters,
        iterative_scan="relaxed_order",
        ef_search=100,
    )


@pytest.mark.anyio
async def test_semantic_retriever_dispatches_hybrid_mode_and_maps_nullable_distance() -> None:
    """
    GIVEN mode='hybrid' and a VectorStoreRepository returning both vector+FTS and FTS-only ChunkMatch rows
    WHEN SemanticRetriever.search is awaited
    THEN search_hybrid is called with query text, vector, filters, and iterative_scan, and distance/score map cleanly.
    """
    query_vec = [0.3] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(
        query_vec=query_vec,
        hybrid_matches=[
            ChunkMatch(
                id=21,
                document_id=5,
                chunk_type="budget_component",
                content="HL7 FHIR R4 patient adapter",
                metadata={"strategy": "structural"},
                distance=None,
                score=1.0 / 61.0,
            ),
            ChunkMatch(
                id=22,
                document_id=5,
                chunk_type="budget_component",
                content="Hospital EHR integration",
                metadata={},
                distance=0.25,
                score=1.0 / 62.0,
            ),
        ],
    )
    filters = SearchFilters(client_sector="healthcare")
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        iterative_scan="relaxed_order",
        ef_search=80,
    )

    response = await retriever.search(
        query="HL7 FHIR R4",
        k=4,
        mode="hybrid",
        filters=filters,
    )

    embedder.embed_one.assert_awaited_once_with("HL7 FHIR R4")
    repository.search_by_cosine_distance.assert_not_called()
    repository.search_hybrid.assert_awaited_once_with(
        "HL7 FHIR R4",
        query_vec,
        k=4,
        filters=filters,
        iterative_scan="relaxed_order",
        ef_search=80,
    )
    assert response.mode == "hybrid"
    assert response.results[0].distance is None
    assert response.results[0].score == pytest.approx(1.0 / 61.0)
    assert response.results[1].distance == pytest.approx(0.25)
    assert response.results[1].score == pytest.approx(1.0 / 62.0)
