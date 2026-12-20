# tests/generation/rag/test_retriever.py
"""Unit tests for ``SemanticRetriever`` orchestration, diversity selection, and unavailability."""

# --- Python Standard Library ---
import asyncio
from datetime import date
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
from tests.conftest import StubReranker


def _make_match(
    chunk_id: int,
    document_id: int,
    *,
    distance: float | None = 0.2,
    score: float | None = None,
    chunk_type: str = "budget_component",
    content: str = "Sample component",
    metadata: dict[str, Any] | None = None,
    document_type: str = "historical_budget",
    source_path: str | None = None,
    document_metadata: dict[str, Any] | None = None,
) -> ChunkMatch:
    """Build a ``ChunkMatch`` fixture with sensible provenance defaults."""
    return ChunkMatch(
        id=chunk_id,
        document_id=document_id,
        source_path=source_path or f"budgets/doc-{document_id}.json",
        document_type=document_type,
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
    filtered_candidates: int | None = None,
) -> tuple[MagicMock, MagicMock]:
    """
    Build mocked ``OpenAIEmbedder`` and ``VectorStoreRepository`` collaborators for retriever unit tests.

    :param query_vec: Optional embedding vector returned by ``embed_one`` and ``embed_many``.
    :param cosine_matches: Optional rows returned by ``search_by_cosine_distance``.
    :param hybrid_matches: Optional rows returned by ``search_hybrid``.
    :param filtered_candidates: Optional pre-threshold cardinality returned with matches.

    :return: Tuple of mocked ``(embedder, repository)`` collaborators.
    """
    default_vec = [0.0] * EMBEDDING_DIMENSIONS if query_vec is None else query_vec
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_one = AsyncMock(return_value=default_vec)
    embedder.embed_many = AsyncMock(return_value=[default_vec])

    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(
        return_value=([] if cosine_matches is None else cosine_matches, filtered_candidates)
    )
    repository.search_hybrid = AsyncMock(
        return_value=([] if hybrid_matches is None else hybrid_matches, filtered_candidates)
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
    GIVEN per-request distance_threshold and max_chunks_per_document >= k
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
        max_chunks_per_document=2,
    )
    assert retriever.iterative_scan == "relaxed_order"
    assert retriever.ef_search == 100
    assert retriever.distance_threshold == pytest.approx(0.6)
    assert retriever.max_chunks_per_document == 2

    response = await retriever.search(
        query="Banking API",
        k=3,
        filters=filters,
        distance_threshold=0.45,
        max_chunks_per_document=3,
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
        rrf_k=60,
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
    THEN pass 1 enforces max_chunks_per_document and subsequent passes backfill round-robin up to k.

    :param doc_sequence: Ordered document_id per ranked chunk (chunk IDs are 1..N).
    :param k: Target result count.
    :param cap: Soft per-document cap for pass 1.
    :param expected_ids: Expected selected chunk_id order.
    """
    matches = [_make_match(idx, doc_id, distance=0.1 * idx) for idx, doc_id in enumerate(doc_sequence, start=1)]
    selected = _select_diverse_matches(matches, k=k, max_chunks_per_document=cap)
    assert [m.id for m in selected] == expected_ids


@pytest.mark.anyio
@pytest.mark.parametrize("bad_queries", [[], ["   "], ["valid query", "\t\n"]], ids=["empty", "single_blank", "contains_blank"])
async def test_search_by_queries_rejects_empty_or_blank_queries(bad_queries: list[str]) -> None:
    """
    GIVEN an empty queries list or a list containing a whitespace-only query
    WHEN SemanticRetriever.search_by_queries is awaited
    THEN ValueError is raised before calling the embedder or repository.

    :param bad_queries: Invalid queries list.
    """
    embedder, repository = _make_retriever_doubles()
    retriever = SemanticRetriever(repository=repository, embedder=embedder)

    with pytest.raises(ValueError, match=r"non-empty list"):
        await retriever.search_by_queries(bad_queries, k=5)

    embedder.embed_one.assert_not_called()
    embedder.embed_many.assert_not_called()
    repository.search_by_cosine_distance.assert_not_called()


@pytest.mark.anyio
async def test_search_by_queries_raises_when_embedder_is_none() -> None:
    """
    GIVEN a SemanticRetriever initialized with embedder=None
    WHEN SemanticRetriever.search_by_queries is awaited
    THEN RetrieverUnavailableError is raised without querying the repository.
    """
    _, repository = _make_retriever_doubles()
    retriever = SemanticRetriever(repository=repository, embedder=None)

    with pytest.raises(RetrieverUnavailableError, match=r"not available"):
        await retriever.search_by_queries(["OAuth2", "Stripe billing"], k=5)

    repository.search_by_cosine_distance.assert_not_called()


@pytest.mark.anyio
async def test_search_by_queries_single_query_delegates_without_embed_many() -> None:
    """
    GIVEN a single-element queries list
    WHEN SemanticRetriever.search_by_queries is awaited
    THEN it delegates to single-query search using embed_one without calling embed_many.
    """
    query_vec = [0.4] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(
        query_vec=query_vec,
        cosine_matches=[_make_match(7, 1, distance=0.12)],
    )
    retriever = SemanticRetriever(repository=repository, embedder=embedder)

    response = await retriever.search_by_queries(["OAuth2 gateway"], k=3)

    embedder.embed_one.assert_awaited_once_with("OAuth2 gateway")
    embedder.embed_many.assert_not_called()
    assert response.query == "OAuth2 gateway"
    assert [r.chunk_id for r in response.results] == [7]


@pytest.mark.anyio
async def test_search_by_queries_round_robin_interleaves_topics_and_enforces_budget_cap() -> None:
    """
    GIVEN 3 sub-queries returning overlapping chunk IDs and >max_chunks_per_document hits from doc 1
    WHEN SemanticRetriever.search_by_queries runs with default fusion='round_robin'
    THEN embed_many is called once, lookups run concurrently, round-robin preserves per-topic top slots, and budget cap applies once.
    """
    vecs = [[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS, [0.3] * EMBEDDING_DIMENSIONS]
    embedder, repository = _make_retriever_doubles()
    embedder.embed_many = AsyncMock(return_value=vecs)

    in_flight = 0
    max_in_flight = 0
    responses_by_call = [
        [_make_match(10, 1, distance=0.35), _make_match(11, 1, distance=0.18)],
        [_make_match(10, 1, distance=0.10), _make_match(12, 1, distance=0.15)],
        [_make_match(10, 1, distance=0.45), _make_match(20, 2, distance=0.22), _make_match(21, 3, distance=0.25)],
    ]
    call_index = 0

    async def _concurrent_cosine(*_args: Any, **_kwargs: Any) -> tuple[list[ChunkMatch], int | None]:
        nonlocal in_flight, max_in_flight, call_index
        idx = call_index
        call_index += 1
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return responses_by_call[idx], 10 + idx

    repository.search_by_cosine_distance = AsyncMock(side_effect=_concurrent_cosine)
    filters = SearchFilters(client_sectors=["ecommerce"])
    retriever = SemanticRetriever(repository=repository, embedder=embedder, max_chunks_per_document=2)

    response = await retriever.search_by_queries(
        ["OAuth2", "Stripe checkout", "order tracking"],
        k=4,
        mode="vector",
        filters=filters,
    )

    embedder.embed_many.assert_awaited_once_with(["OAuth2", "Stripe checkout", "order tracking"])
    assert repository.search_by_cosine_distance.await_count == 3
    assert max_in_flight == 3
    assert response.query == "OAuth2 | Stripe checkout | order tracking"
    assert response.low_confidence is False
    # Round-robin order: [10 (doc 1), 11 (doc 1), 12 (doc 1 -> capped!), 20 (doc 2), 21 (doc 3)].
    assert [r.chunk_id for r in response.results] == [10, 11, 20, 21]
    assert response.results[0].distance == pytest.approx(0.35)
    assert all(r.score is None for r in response.results)


@pytest.mark.anyio
async def test_search_by_queries_rrf_fuses_consensus_in_vector_and_hybrid_modes() -> None:
    """
    GIVEN multi-query rankings where consensus chunk 20 appears across sub-queries in vector and hybrid modes
    WHEN SemanticRetriever.search_by_queries runs with fusion='rrf'
    THEN consensus outranks one-hit spikes, best-ranked metadata is preserved, and vector SearchResult.score stays None.
    """
    vecs = [[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS, [0.3] * EMBEDDING_DIMENSIONS]
    embedder, repository = _make_retriever_doubles()
    embedder.embed_many = AsyncMock(return_value=vecs)
    repository.search_by_cosine_distance = AsyncMock(
        side_effect=[
            ([_make_match(10, 1, distance=0.10), _make_match(20, 2, distance=0.30)], None),
            ([_make_match(30, 3, distance=0.15), _make_match(20, 2, distance=0.20)], None),
            ([_make_match(40, 4, distance=0.18), _make_match(20, 2, distance=0.25)], None),
        ]
    )
    retriever = SemanticRetriever(repository=repository, embedder=embedder, rrf_k=60)

    vector_response = await retriever.search_by_queries(
        ["auth login", "SSO auth", "identity provider"],
        k=4,
        mode="vector",
        fusion="rrf",
    )

    assert vector_response.results[0].chunk_id == 20
    assert vector_response.results[0].distance == pytest.approx(0.20)
    assert all(r.score is None for r in vector_response.results)

    # Hybrid mode retains highest hybrid score and non-null distance when available; empty results -> low_confidence=True.
    embedder.embed_many = AsyncMock(return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS])
    repository.search_hybrid = AsyncMock(
        side_effect=[
            (
                [
                    _make_match(30, 1, distance=None, score=0.020),
                    _make_match(31, 2, distance=0.30, score=0.020),
                ],
                None,
            ),
            (
                [
                    _make_match(30, 1, distance=0.15, score=0.030),
                    _make_match(32, 3, distance=None, score=0.020),
                ],
                None,
            ),
        ]
    )
    hybrid_response = await retriever.search_by_queries(
        ["HL7 FHIR", "patient records"],
        k=3,
        mode="hybrid",
        fusion="rrf",
    )
    assert [r.chunk_id for r in hybrid_response.results] == [30, 31, 32]
    assert hybrid_response.results[0].score == pytest.approx(0.030)
    assert hybrid_response.results[0].distance == pytest.approx(0.15)

    repository.search_hybrid = AsyncMock(side_effect=[([], None), ([], None)])
    empty_response = await retriever.search_by_queries(
        ["unknown one", "unknown two"],
        k=3,
        mode="hybrid",
        fusion="rrf",
    )
    assert empty_response.results == []
    assert empty_response.low_confidence is True


@pytest.mark.anyio
async def test_semantic_retriever_rerank_override_widens_recall_rescores_and_caps_diversity() -> None:
    """
    GIVEN reranker_enabled=False and a StubReranker scoring 3 chunks from doc 1 above 2 chunks from doc 2
    WHEN SemanticRetriever.search is awaited with rerank=True, k=3, and max_chunks_per_document=2
    THEN wide recall runs, cross-encoder rescores, diversity cap applies after rescoring, and ties preserve recall order.
    """
    query_vec = [0.5] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(
        query_vec=query_vec,
        cosine_matches=[
            _make_match(1, 2, content="doc2-first", distance=0.10),
            _make_match(2, 2, content="doc2-second", distance=0.15),
            _make_match(3, 1, content="doc1-tie-a", distance=0.25),
            _make_match(4, 1, content="doc1-tie-b", distance=0.30),
            _make_match(5, 1, content="doc1-top", distance=0.40),
        ],
    )
    stub = StubReranker(
        scores_by_substring={
            "doc1-top": 5.0,
            "doc1-tie-a": 3.0,
            "doc1-tie-b": 3.0,
            "doc2-second": 2.0,
            "doc2-first": 1.0,
        }
    )
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=stub,
        reranker_enabled=False,
        recall_top_k=50,
    )

    response = await retriever.search(
        query="HL7 FHIR integration",
        k=3,
        max_chunks_per_document=2,
        rerank=True,
    )

    repository.search_by_cosine_distance.assert_awaited_once_with(
        query_vec,
        k=50,
        filters=None,
        distance_threshold=0.6,
        iterative_scan="strict_order",
        ef_search=40,
    )
    assert len(stub.calls) == 1
    assert response.reranked is True
    assert response.rerank_time_ms >= 0
    assert response.low_confidence is False
    # Reranked order before diversity cap: [5 (5.0, doc 1), 3 (3.0, doc 1), 4 (3.0, doc 1 -> capped), 2 (2.0, doc 2), 1 (1.0, doc 2)].
    assert [r.chunk_id for r in response.results] == [5, 3, 2]
    assert [r.rerank_score for r in response.results] == pytest.approx([5.0, 3.0, 2.0])
    assert response.results[0].distance == pytest.approx(0.40)


@pytest.mark.anyio
async def test_semantic_retriever_rerank_false_override_skips_reranker() -> None:
    """
    GIVEN reranker_enabled=True and a StubReranker
    WHEN SemanticRetriever.search is awaited with rerank=False
    THEN cross-encoder scoring is skipped and reranked=False, rerank_time_ms=0, rerank_score=None.
    """
    embedder, repository = _make_retriever_doubles(
        hybrid_matches=[_make_match(10, 1, content="OAuth2 JWT", distance=0.2, score=0.03)],
    )
    stub = StubReranker(default_score=9.0)
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=stub,
        reranker_enabled=True,
        rrf_k=45,
    )

    response = await retriever.search(query="OAuth2", k=2, mode="hybrid", rerank=False)

    repository.search_hybrid.assert_awaited_once()
    assert repository.search_hybrid.await_args.kwargs["rrf_k"] == 45
    assert stub.calls == []
    assert response.reranked is False
    assert response.rerank_time_ms == 0
    assert response.results[0].rerank_score is None


@pytest.mark.anyio
async def test_semantic_retriever_zero_hits_short_circuits_before_reranker() -> None:
    """
    GIVEN reranker_enabled=True and a repository returning zero candidates
    WHEN SemanticRetriever.search is awaited
    THEN the reranker is never invoked and low_confidence=True, reranked=False, rerank_time_ms=0.
    """
    embedder, repository = _make_retriever_doubles(cosine_matches=[])
    stub = StubReranker(default_score=1.0)
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=stub,
        reranker_enabled=True,
    )

    response = await retriever.search(query="no match query", k=5)

    assert stub.calls == []
    assert response.results == []
    assert response.low_confidence is True
    assert response.reranked is False
    assert response.rerank_time_ms == 0


@pytest.mark.anyio
async def test_semantic_retriever_raises_when_rerank_active_without_reranker() -> None:
    """
    GIVEN a SemanticRetriever with reranker=None
    WHEN search or search_by_queries is awaited with rerank=True
    THEN RetrieverUnavailableError is raised with reason='reranker_unavailable' before embedding or DB calls.
    """
    embedder, repository = _make_retriever_doubles()
    retriever = SemanticRetriever(repository=repository, embedder=embedder, reranker=None)

    with pytest.raises(RetrieverUnavailableError, match=r"Reranker service is not available") as exc_info:
        await retriever.search(query="OAuth2", k=5, rerank=True)
    assert exc_info.value.reason == "reranker_unavailable"

    with pytest.raises(RetrieverUnavailableError, match=r"Reranker service is not available"):
        await retriever.search_by_queries(["OAuth2", "JWT"], k=5, rerank=True)

    embedder.embed_one.assert_not_called()
    embedder.embed_many.assert_not_called()
    repository.search_by_cosine_distance.assert_not_called()


@pytest.mark.anyio
async def test_semantic_retriever_raises_when_reranker_returns_mismatched_score_count() -> None:
    """
    GIVEN a reranker returning fewer scores than candidate chunks
    WHEN SemanticRetriever.search runs with rerank=True
    THEN RuntimeError is raised rather than silently dropping candidates.
    """
    embedder, repository = _make_retriever_doubles(
        cosine_matches=[_make_match(1, 1, content="a"), _make_match(2, 2, content="b")],
    )
    stub = StubReranker(fixed_scores=[1.0])
    retriever = SemanticRetriever(repository=repository, embedder=embedder, reranker=stub)

    with pytest.raises(RuntimeError, match=r"Expected|returned 1 scores for 2"):
        await retriever.search(query="OAuth2", k=2, rerank=True)


@pytest.mark.anyio
async def test_search_by_queries_runs_single_batched_rerank_pass_capped_to_recall_top_k() -> None:
    """
    GIVEN multiple sub-queries with overlapping hits and recall_top_k=3
    WHEN search_by_queries runs with rerank=True
    THEN it deduplicates, caps pooled hits to recall_top_k, runs one reranker pass against joined queries, and caps per-budget afterward.
    """
    vecs = [[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS]
    embedder, repository = _make_retriever_doubles()
    embedder.embed_many = AsyncMock(return_value=vecs)
    repository.search_by_cosine_distance = AsyncMock(
        side_effect=[
            (
                [
                    _make_match(10, 1, content="weak-first", distance=0.10),
                    _make_match(11, 2, content="best-reranked", distance=0.20),
                ],
                None,
            ),
            (
                [
                    _make_match(11, 2, content="best-reranked", distance=0.15),
                    _make_match(12, 3, content="mid-reranked", distance=0.25),
                    _make_match(13, 4, content="dropped-by-recall-cap", distance=0.35),
                ],
                None,
            ),
        ]
    )
    stub = StubReranker(
        scores_by_substring={
            "best-reranked": 4.0,
            "mid-reranked": 2.5,
            "weak-first": 0.5,
            "dropped-by-recall-cap": 9.9,
        }
    )
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=stub,
        recall_top_k=3,
        max_chunks_per_document=2,
    )

    response = await retriever.search_by_queries(["OAuth2", "JWT auth"], k=2, rerank=True)

    assert len(stub.calls) == 1
    assert stub.calls[0][0] == "OAuth2 | JWT auth"
    assert len(stub.calls[0][1]) == 3
    assert response.reranked is True
    assert response.rerank_time_ms >= 0
    assert [r.chunk_id for r in response.results] == [11, 12]
    assert [r.rerank_score for r in response.results] == pytest.approx([4.0, 2.5])


@pytest.mark.anyio
async def test_search_by_queries_uses_explicit_rerank_query_for_scoring_and_response() -> None:
    """
    GIVEN multiple sub-queries and an explicit rerank_query override
    WHEN search_by_queries runs with rerank=True
    THEN CrossEncoderReranker scores against rerank_query and SearchResponse.query records rerank_query.
    """
    vecs = [[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS]
    embedder, repository = _make_retriever_doubles()
    embedder.embed_many = AsyncMock(return_value=vecs)
    repository.search_by_cosine_distance = AsyncMock(
        side_effect=[
            ([_make_match(10, 1, content="auth service", distance=0.20)], None),
            ([_make_match(11, 2, content="jwt middleware", distance=0.25)], None),
        ]
    )
    stub = StubReranker(scores_by_substring={"jwt": 3.0, "auth": 1.0})
    retriever = SemanticRetriever(repository=repository, embedder=embedder, reranker=stub)

    response = await retriever.search_by_queries(
        ["OAuth2 SSO", "JWT token auth"],
        k=2,
        rerank=True,
        fusion="rrf",
        rerank_query="How much does enterprise authentication cost",
    )

    assert len(stub.calls) == 1
    assert stub.calls[0][0] == "How much does enterprise authentication cost"
    assert response.query == "How much does enterprise authentication cost"
    assert [r.chunk_id for r in response.results] == [11, 10]


@pytest.mark.anyio
async def test_search_by_queries_single_query_forwards_rerank_override() -> None:
    """
    GIVEN a single-element queries list and rerank=True
    WHEN SemanticRetriever.search_by_queries is awaited
    THEN it forwards rerank=True to single-query search without calling embed_many.
    """
    embedder, repository = _make_retriever_doubles(
        cosine_matches=[_make_match(7, 1, content="HL7 FHIR R4", distance=0.12)],
    )
    stub = StubReranker(scores_by_substring={"FHIR": 3.5})
    retriever = SemanticRetriever(repository=repository, embedder=embedder, reranker=stub)

    response = await retriever.search_by_queries(["FHIR R4"], k=3, rerank=True)

    embedder.embed_many.assert_not_called()
    assert len(stub.calls) == 1
    assert response.reranked is True
    assert response.results[0].rerank_score == pytest.approx(3.5)


@pytest.mark.anyio
async def test_search_by_queries_multi_document_type_round_robin_and_provenance() -> None:
    """
    GIVEN two target document types and per-document-type matches with overlapping or disparate distances
    WHEN search_by_queries runs with rerank disabled
    THEN it embeds once, fans out scoped lookups concurrently, merges round-robin, and preserves document_type provenance.
    """
    query_vec = [0.2] * EMBEDDING_DIMENSIONS
    embedder, repository = _make_retriever_doubles(query_vec=query_vec)

    async def _scoped_cosine(_vec: list[float], **kwargs: Any) -> tuple[list[ChunkMatch], int | None]:
        doc_types = kwargs["filters"].document_types
        if doc_types == ["historical_budget"]:
            return (
                [
                    _make_match(1, 10, document_type="historical_budget", distance=0.40),
                    _make_match(2, 11, document_type="historical_budget", distance=0.45),
                ],
                12,
            )
        return (
            [
                _make_match(3, 20, document_type="meeting_transcript", chunk_type="transcript_topic", distance=0.10),
                _make_match(4, 21, document_type="technical_doc", chunk_type="doc_section", distance=0.20),
            ],
            5,
        )

    repository.search_by_cosine_distance = AsyncMock(side_effect=_scoped_cosine)
    retriever = SemanticRetriever(repository=repository, embedder=embedder, max_chunks_per_document=2)

    response = await retriever.search_by_queries(
        ["SAP integration scope"],
        k=4,
        document_types=["historical_budget", "meeting_transcript"],
    )

    embedder.embed_one.assert_awaited_once_with("SAP integration scope")
    embedder.embed_many.assert_not_called()
    assert repository.search_by_cosine_distance.await_count == 2
    assert [r.chunk_id for r in response.results] == [1, 3, 2, 4]
    assert [r.document_type for r in response.results] == [
        "historical_budget",
        "meeting_transcript",
        "historical_budget",
        "technical_doc",
    ]


@pytest.mark.anyio
async def test_search_by_queries_multi_document_type_reranks_capped_pool_once() -> None:
    """
    GIVEN multiple document types and sub-queries with rerank=True and recall_top_k=3
    WHEN search_by_queries runs
    THEN per-document-type results merge round-robin, cap to recall_top_k, rescore once, and enforce max_chunks_per_document.
    """
    vecs = [[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS]
    embedder, repository = _make_retriever_doubles()
    embedder.embed_many = AsyncMock(return_value=vecs)

    async def _scoped_cosine(_vec: list[float], **kwargs: Any) -> tuple[list[ChunkMatch], int | None]:
        doc_types = kwargs["filters"].document_types
        if doc_types == ["historical_budget"]:
            return (
                [
                    _make_match(10, 1, document_type="historical_budget", content="budget-low", distance=0.20),
                    _make_match(11, 1, document_type="historical_budget", content="budget-mid", distance=0.30),
                ],
                8,
            )
        return (
            [
                _make_match(20, 2, document_type="technical_doc", chunk_type="doc_section", content="doc-best", distance=0.25),
                _make_match(21, 3, document_type="technical_doc", chunk_type="doc_section", content="doc-dropped", distance=0.35),
            ],
            3,
        )

    repository.search_by_cosine_distance = AsyncMock(side_effect=_scoped_cosine)
    stub = StubReranker(
        scores_by_substring={
            "doc-best": 9.0,
            "budget-mid": 4.0,
            "budget-low": 1.0,
            "doc-dropped": 99.0,
        }
    )
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=stub,
        recall_top_k=3,
        max_chunks_per_document=1,
    )

    response = await retriever.search_by_queries(
        ["OAuth2", "SSO"],
        k=3,
        rerank=True,
        document_types=["historical_budget", "technical_doc"],
        rerank_query="OAuth2 SSO architecture",
    )

    assert len(stub.calls) == 1
    assert stub.calls[0][0] == "OAuth2 SSO architecture"
    assert len(stub.calls[0][1]) == 3
    assert response.reranked is True
    assert [r.chunk_id for r in response.results] == [20, 11, 10]
    assert [r.document_type for r in response.results] == [
        "technical_doc",
        "historical_budget",
        "historical_budget",
    ]
    assert response.filtered_candidates == {"historical_budget": 8, "technical_doc": 3}


@pytest.mark.anyio
async def test_semantic_retriever_temporal_decay_runs_after_rerank_and_before_diversity_cap() -> None:
    """
    GIVEN rerank=True, temporal_decay=True, and a stale chunk slightly outranking a fresh sibling on raw rerank score
    WHEN SemanticRetriever.search runs with max_chunks_per_document=1 and explicit reference_date
    THEN reranking scores all candidates first, temporal decay reorders fresh ahead of stale before capping,
    and final_score is populated without altering raw distance or rerank_score.
    """
    embedder, repository = _make_retriever_doubles(
        cosine_matches=[
            _make_match(
                1,
                10,
                content="stale-sibling",
                distance=0.15,
                document_type="meeting_transcript",
                document_metadata={"meeting_date": "2019-06-01"},
            ),
            _make_match(
                2,
                10,
                content="fresh-sibling",
                distance=0.35,
                document_type="meeting_transcript",
                document_metadata={"meeting_date": "2026-06-01"},
            ),
        ]
    )
    stub = StubReranker(scores_by_substring={"stale-sibling": 2.0, "fresh-sibling": 1.8})
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=stub,
        temporal_decay_enabled=False,
        temporal_decay_half_life_days=900,
    )

    response = await retriever.search(
        query="API timeline",
        k=1,
        max_chunks_per_document=1,
        rerank=True,
        temporal_decay=True,
        reference_date=date(2026, 12, 20),
    )

    assert response.reranked is True
    assert response.temporal_decay_applied is True
    assert [r.chunk_id for r in response.results] == [2]
    assert response.results[0].distance == pytest.approx(0.35)
    assert response.results[0].rerank_score == pytest.approx(1.8)
    assert response.results[0].final_score is not None and response.results[0].final_score > 0.0


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("default_enabled", "override", "expect_applied"),
    [
        (False, None, False),
        (False, True, True),
        (True, False, False),
        (True, None, True),
    ],
    ids=["default-off", "override-on", "override-off", "default-on"],
)
async def test_semantic_retriever_temporal_decay_toggle_matrix(
    default_enabled: bool,
    override: bool | None,
    expect_applied: bool,
) -> None:
    """
    GIVEN server-wide temporal_decay_enabled and per-request temporal_decay override
    WHEN SemanticRetriever.search executes
    THEN temporal_decay_applied and final_score reflect the resolved toggle without mutating distance.
    """
    embedder, repository = _make_retriever_doubles(
        cosine_matches=[
            _make_match(1, 1, distance=0.2, document_metadata={"year": 2020}),
            _make_match(2, 2, distance=0.25, document_metadata={"year": 2026}),
        ]
    )
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        temporal_decay_enabled=default_enabled,
        temporal_decay_half_life_days=900,
    )

    response = await retriever.search(
        query="OAuth2 API",
        k=2,
        temporal_decay=override,
        reference_date=date(2026, 12, 20),
    )

    assert response.temporal_decay_applied is expect_applied
    if expect_applied:
        assert [r.chunk_id for r in response.results] == [2, 1]
        assert all(r.final_score is not None for r in response.results)
    else:
        assert [r.chunk_id for r in response.results] == [1, 2]
        assert all(r.final_score is None for r in response.results)


@pytest.mark.anyio
async def test_semantic_retriever_filtered_candidates_deduplicates_subqueries_and_zero_hits() -> None:
    """
    GIVEN transformed sub-queries sharing identical metadata filters and zero-hit filtered responses
    WHEN SemanticRetriever.search_by_queries and search execute
    THEN filtered_candidates records one count per group without summing sub-queries, and zero hits set temporal_decay_applied=False.
    """
    embedder, repository = _make_retriever_doubles()
    embedder.embed_many = AsyncMock(return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS])
    repository.search_by_cosine_distance = AsyncMock(
        side_effect=[
            ([], 0),
            ([], 0),
        ]
    )
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        temporal_decay_enabled=True,
    )

    response = await retriever.search_by_queries(
        ["auth login", "SSO auth"],
        k=3,
        filters=SearchFilters(tech_stack=["rust"]),
        reference_date=date(2026, 12, 20),
    )

    assert response.results == []
    assert response.low_confidence is True
    assert response.temporal_decay_applied is False
    assert response.filtered_candidates == {"all": 0}
