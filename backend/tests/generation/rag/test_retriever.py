# tests/generation/rag/test_retriever.py
"""Unit tests for ``SemanticRetriever`` orchestration, diversity selection, and unavailability."""

# --- Python Standard Library ---
from typing import Any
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
from aie_estimator.generation.rag.retriever import (
    RetrieverUnavailableError,
    SemanticRetriever,
    _select_diverse_matches,
)
from aie_estimator.schemas.search import SearchFilters


def _make_match(
    chunk_id: int,
    document_id: int,
    *,
    distance: float | None = 0.2,
    score: float | None = None,
    chunk_type: str = "budget_component",
    content: str = "Sample component",
    metadata: dict[str, Any] | None = None,
    source_path: str | None = None,
    document_metadata: dict[str, Any] | None = None,
) -> ChunkMatch:
    """Build a ``ChunkMatch`` fixture with sensible provenance defaults."""
    return ChunkMatch(
        id=chunk_id,
        document_id=document_id,
        source_path=source_path or f"budgets/doc-{document_id}.json",
        document_metadata=document_metadata if document_metadata is not None else {"budget_id": f"BUD-{document_id}"},
        chunk_type=chunk_type,
        content=content,
        metadata=metadata if metadata is not None else {},
        distance=distance,
        score=score,
    )


def _make_retriever_doubles(
    *,
    query_vec: list[float] | None = None,
    cosine_matches: list[ChunkMatch] | None = None,
    hybrid_matches: list[ChunkMatch] | None = None,
) -> tuple[MagicMock, MagicMock]:
    """Build mocked ``OpenAIEmbedder`` and ``VectorStoreRepository`` collaborators for retriever unit tests."""
    default_vec = [0.0] * EMBEDDING_DIMENSIONS if query_vec is None else query_vec
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_one = AsyncMock(return_value=default_vec)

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
    THEN embed_one and search_by_cosine_distance are called with over-fetched pool, threshold, and provenance maps to SearchResult.
    """
    query_vec = [0.1] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(
        query_vec=query_vec,
        cosine_matches=[
            _make_match(
                12,
                3,
                content="OAuth2 backend service",
                metadata={"strategy": "structural"},
                distance=0.15,
                source_path="budgets/bud-3.json",
                document_metadata={"budget_id": "BUD-3", "country": "ES", "total_estimated_hours": 400},
            ),
            _make_match(
                19,
                4,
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
        k=20,
        filters=None,
        distance_threshold=0.6,
        iterative_scan="strict_order",
        ef_search=40,
    )
    assert response.query == "OAuth2 API"
    assert response.k == 5
    assert response.mode == "vector"
    assert response.search_time_ms >= 0
    assert response.embedding_time_ms >= 0
    assert response.db_time_ms >= 0
    assert response.low_confidence is False
    assert [r.chunk_id for r in response.results] == [12, 19]
    assert response.results[0].distance == pytest.approx(0.15)
    assert response.results[0].score is None
    assert response.results[0].source_path == "budgets/bud-3.json"
    assert response.results[0].document_metadata == {
        "budget_id": "BUD-3",
        "country": "ES",
        "total_estimated_hours": 400,
    }


@pytest.mark.anyio
async def test_semantic_retriever_soft_fails_when_threshold_filters_all_candidates() -> None:
    """
    GIVEN a VectorStoreRepository returning zero matches
    WHEN SemanticRetriever.search is awaited
    THEN SearchResponse has results == [] and low_confidence == True.
    """
    embedder, repository = _make_retriever_doubles(cosine_matches=[])

    retriever = SemanticRetriever(repository=repository, embedder=embedder)
    response = await retriever.search(query="unrelated topic", k=3)

    assert response.results == []
    assert response.low_confidence is True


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
async def test_semantic_retriever_forwards_overrides_and_skips_overfetch_when_cap_meets_k() -> None:
    """
    GIVEN per-request distance_threshold and max_chunks_per_budget >= k
    WHEN SemanticRetriever.search is awaited
    THEN overrides are forwarded and repository fetch_k equals k without unnecessary over-fetching.
    """
    query_vec = [0.2] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(query_vec=query_vec)
    filters = SearchFilters(client_sectors=["finance"], year_min=2024, year_max=2024)

    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        iterative_scan="relaxed_order",
        ef_search=100,
        distance_threshold=0.6,
        max_chunks_per_budget=2,
    )
    assert retriever.iterative_scan == "relaxed_order"
    assert retriever.ef_search == 100
    assert retriever.distance_threshold == pytest.approx(0.6)
    assert retriever.max_chunks_per_budget == 2

    response = await retriever.search(
        query="Banking API",
        k=3,
        filters=filters,
        distance_threshold=0.45,
        max_chunks_per_budget=3,
    )

    assert response.results == []
    assert response.low_confidence is True
    repository.search_by_cosine_distance.assert_awaited_once_with(
        query_vec,
        k=3,
        filters=filters,
        distance_threshold=0.45,
        iterative_scan="relaxed_order",
        ef_search=100,
    )


@pytest.mark.anyio
async def test_semantic_retriever_dispatches_hybrid_mode_and_maps_nullable_distance() -> None:
    """
    GIVEN mode='hybrid' and a VectorStoreRepository returning both vector+FTS and FTS-only ChunkMatch rows
    WHEN SemanticRetriever.search is awaited
    THEN search_hybrid is called with query text, vector, filters, threshold, and results map cleanly.
    """
    query_vec = [0.3] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(
        query_vec=query_vec,
        hybrid_matches=[
            _make_match(
                21,
                5,
                content="HL7 FHIR R4 patient adapter",
                metadata={"strategy": "structural"},
                distance=None,
                score=1.0 / 61.0,
            ),
            _make_match(
                22,
                5,
                content="Hospital EHR integration",
                metadata={},
                distance=0.25,
                score=1.0 / 62.0,
            ),
        ],
    )
    filters = SearchFilters(client_sectors=["healthcare"])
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
        k=20,
        filters=filters,
        distance_threshold=0.6,
        iterative_scan="relaxed_order",
        ef_search=80,
    )
    assert response.mode == "hybrid"
    assert response.low_confidence is False
    assert response.results[0].distance is None
    assert response.results[0].score == pytest.approx(1.0 / 61.0)
    assert response.results[1].distance == pytest.approx(0.25)
    assert response.results[1].score == pytest.approx(1.0 / 62.0)


@pytest.mark.parametrize(
    ("doc_sequence", "k", "cap", "expected_ids"),
    [
        # Doc 1 has 4 chunks and docs 2 & 3 have 3: limit doc 1 to 2 chunks and fill the remaining 3 slots from docs 2 & 3.
        ([1, 1, 1, 1, 2, 3, 2], 5, 2, [1, 2, 5, 6, 7]),
        # Doc 1 has 4 chunks and doc 2 has 1: take 2 from doc 1 and 1 from doc 2, then add doc 1's remaining 2 chunks to reach k=5.
        ([1, 1, 1, 1, 2], 5, 2, [1, 2, 5, 3, 4]),
        # Docs 1 and 2 each have 3 chunks with cap=1: take 1 from each first ([1, 4]), then alternate leftover chunks ([2, 5, 3]).
        ([1, 1, 1, 2, 2, 2], 5, 1, [1, 4, 2, 5, 3]),
    ],
    ids=["cap-dominant-budget", "round-robin-backfill-single-overflow", "round-robin-backfill-multi-overflow"],
)
def test_select_diverse_matches_soft_cap_and_round_robin_backfill(
    doc_sequence: list[int],
    k: int,
    cap: int,
    expected_ids: list[int],
) -> None:
    """
    GIVEN ranked ChunkMatch rows across one or more documents
    WHEN _select_diverse_matches runs with soft cap and target k
    THEN pass 1 enforces max_chunks_per_budget and subsequent passes backfill round-robin up to k.

    :param doc_sequence: Ordered document_id per ranked chunk (chunk IDs are 1..N).
    :param k: Target result count.
    :param cap: Soft per-document cap for pass 1.
    :param expected_ids: Expected selected chunk_id order.
    """
    matches = [_make_match(idx, doc_id, distance=0.1 * idx) for idx, doc_id in enumerate(doc_sequence, start=1)]
    selected = _select_diverse_matches(matches, k=k, max_chunks_per_budget=cap)
    assert [m.id for m in selected] == expected_ids
