# tests/api/test_search_router.py
"""HTTP router tests for ``POST /api/v1/search``."""

# --- Python Standard Library ---
from collections.abc import Generator
from typing import Any, Final
from unittest.mock import AsyncMock, patch

# --- Third Party Libraries ---
from fastapi.testclient import TestClient
import httpx
from openai import APIConnectionError, RateLimitError
import psycopg
import pytest
from structlog.testing import capture_logs

# --- App modules ---
from aie_estimator.api.rag import search_execution
from aie_estimator.dependencies import (
    get_embedder,
    get_query_router,
    get_query_transformer,
    get_reranker,
    get_semantic_retriever,
    get_settings,
    get_vector_store_repository,
)
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkMatch,
)
from aie_estimator.generation.rag.query_transform import QueryTransformResult, QueryTransformer
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.generation.rag.router import QueryRouter, RoutingDecision
from aie_estimator.schemas.search import SearchFilters
from aie_estimator.server import create_app
from aie_estimator.settings import Environment, Settings
from tests.conftest import StubReranker, make_mock_tracer, make_search_doubles, span_attrs

_URL: Final[str] = "/api/v1/search"
_REQUEST: Final[httpx.Request] = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def _build_client(
    *,
    embedder: Any = None,
    repository: Any = None,
    retriever: SemanticRetriever | None = None,
    reranker: Any = None,
    query_transformer: Any = None,
    query_router: Any = None,
    settings: Settings | None = None,
) -> Generator[TestClient]:
    """Yield a FastAPI ``TestClient`` with overridden search dependencies."""
    resolved_settings = settings if settings is not None else Settings(app_env=Environment.TEST)
    app = create_app(settings=resolved_settings)
    app.dependency_overrides[get_settings] = lambda: resolved_settings
    app.dependency_overrides[get_query_transformer] = lambda: query_transformer
    app.dependency_overrides[get_query_router] = lambda: query_router
    if retriever is not None:
        app.dependency_overrides[get_semantic_retriever] = lambda: retriever
    else:
        app.dependency_overrides[get_embedder] = lambda: embedder
        app.dependency_overrides[get_vector_store_repository] = lambda: repository
        if reranker is not None:
            app.dependency_overrides[get_reranker] = lambda: reranker
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_search_returns_ranked_results_and_logs_without_raw_query() -> None:
    """
    GIVEN a populated vector repository and a valid query
    WHEN POST /api/v1/search is called
    THEN HTTP 200 returns ranked results and telemetry excludes raw query text, vectors, and chunk content.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=42,
                document_id=7,
                source_path="budgets/bud-1.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "BUD-1", "country": "ES", "total_estimated_hours": 320},
                chunk_type="budget_component",
                content="Secret chunk body text",
                metadata={"chunk_id": "BUD-1::AUTH"},
                distance=0.12,
            ),
            ChunkMatch(
                id=99,
                document_id=8,
                source_path="budgets/bud-2.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "BUD-2"},
                chunk_type="budget_segment",
                content="Another chunk body",
                metadata={},
                distance=0.34,
            ),
        ],
    )

    for client in _build_client(embedder=embedder, repository=repository):
        with capture_logs() as logs:
            response = client.post(_URL, json={"query": "OAuth2 fintech portal", "k": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "OAuth2 fintech portal"
    assert body["k"] == 2
    assert body["mode"] == "vector"
    assert isinstance(body["search_time_ms"], int)
    assert isinstance(body["embedding_time_ms"], int)
    assert isinstance(body["db_time_ms"], int)
    assert body["low_confidence"] is False
    assert [item["chunk_id"] for item in body["results"]] == [42, 99]
    assert body["results"][0]["distance"] == pytest.approx(0.12)
    assert body["results"][0]["score"] is None
    assert body["results"][0]["source_path"] == "budgets/bud-1.json"
    assert body["results"][0]["document_metadata"]["budget_id"] == "BUD-1"

    events = [entry["event"] for entry in logs]
    assert "search_query_started" in events
    assert "search_query_completed" in events
    serialized_logs = str(logs)
    assert "OAuth2 fintech portal" not in serialized_logs
    assert "Secret chunk body text" not in serialized_logs


def test_search_empty_corpus_returns_200_with_empty_results() -> None:
    """
    GIVEN a repository returning zero chunks
    WHEN POST /api/v1/search is called
    THEN HTTP 200 returns results: [].
    """
    embedder, repository = make_search_doubles()

    for client in _build_client(embedder=embedder, repository=repository):
        response = client.post(_URL, json={"query": "empty corpus check"})

    assert response.status_code == 200
    body = response.json()
    assert body["k"] == 5
    assert body["results"] == []
    assert body["low_confidence"] is True


@pytest.mark.parametrize(
    ("request_filters", "expected_has_filters", "expected_filter_fields", "expected_iterative_scan"),
    [
        (
            {"client_sectors": ["finance"], "main_technology": "Python", "year_min": 2022},
            True,
            ("client_sectors", "main_technology", "year_min"),
            "relaxed_order",
        ),
        ({}, False, (), "off"),
    ],
    ids=["active-filters", "empty-filters"],
)
def test_search_with_filters_forwards_contract_and_records_non_pii_telemetry(
    request_filters: dict[str, Any],
    expected_has_filters: bool,
    expected_filter_fields: tuple[str, ...],
    expected_iterative_scan: str,
) -> None:
    """
    GIVEN a POST /api/v1/search payload with active or empty SearchFilters and a custom retriever iterative_scan
    WHEN the request succeeds
    THEN filters are forwarded, rag.search span reads retriever.iterative_scan, and values are omitted from telemetry.

    :param request_filters: Filter dictionary included in the search payload.
    :param expected_has_filters: Expected boolean has_filters telemetry flag.
    :param expected_filter_fields: Expected sorted active filter field names.
    :param expected_iterative_scan: Expected effective iterative_scan mode recorded on the span.
    """
    embedder, repository = make_search_doubles()
    retriever = SemanticRetriever(
        repository=repository,
        embedder=embedder,
        iterative_scan="relaxed_order",
        ef_search=100,
    )

    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(retriever=retriever):
            with capture_logs() as logs:
                response = client.post(
                    _URL,
                    json={
                        "query": "OAuth2 fintech portal",
                        "k": 4,
                        "routing": False,
                        "distance_threshold": 0.45,
                        "max_chunks_per_document": 1,
                        "filters": request_filters,
                    },
                )

    assert response.status_code == 200
    repository.search_by_cosine_distance.assert_awaited_once_with(
        [0.1] * EMBEDDING_DIMENSIONS,
        k=20,
        filters=SearchFilters.model_validate(request_filters),
        distance_threshold=0.45,
        iterative_scan="relaxed_order",
        ef_search=100,
    )

    recorded_attrs = span_attrs(mock_span)
    assert recorded_attrs["search.mode"] == "vector"
    assert recorded_attrs["search.ef_search"] == 100
    assert recorded_attrs["search.has_filters"] is expected_has_filters
    assert recorded_attrs["search.filter_count"] == len(expected_filter_fields)
    assert recorded_attrs["search.filter_fields"] == expected_filter_fields
    assert recorded_attrs["search.iterative_scan"] == expected_iterative_scan
    assert recorded_attrs["search.low_confidence"] is True
    assert isinstance(recorded_attrs["search.embedding_time_ms"], int)
    assert isinstance(recorded_attrs["search.db_time_ms"], int)
    assert "finance" not in str(recorded_attrs)
    assert "Python" not in str(recorded_attrs)

    started_log = next(entry for entry in logs if entry["event"] == "search_query_started")
    assert started_log["mode"] == "vector"
    assert started_log["has_filters"] is expected_has_filters
    assert started_log["filter_count"] == len(expected_filter_fields)
    assert started_log["filter_fields"] == expected_filter_fields

    completed_log = next(entry for entry in logs if entry["event"] == "search_query_completed")
    assert completed_log["mode"] == "vector"
    assert completed_log["low_confidence"] is True
    assert isinstance(completed_log["embedding_time_ms"], int)
    assert isinstance(completed_log["db_time_ms"], int)
    assert completed_log["has_filters"] is expected_has_filters
    assert completed_log["filter_count"] == len(expected_filter_fields)

    serialized_logs = str(logs)
    assert "finance" not in serialized_logs
    assert "Python" not in serialized_logs


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "valid", "k": 0},
        {"query": "valid", "k": 51},
        {"query": "valid", "mode": "keyword"},
        {"query": "valid", "rerank": "maybe"},
        {"query": "valid", "rerank": 123},
        {"query": "valid", "transform": "expand"},
        {"query": "valid", "transform": 123},
        {"query": "valid", "routing": "auto"},
        {"query": "valid", "routing": 1},
        {"query": "valid", "temporal_decay": "recent"},
        {"query": "valid", "temporal_decay": 1},
        {"query": "valid", "reference_date": "2026-01-01"},
        {"query": "valid", "distance_threshold": -0.1},
        {"query": "valid", "distance_threshold": 2.5},
        {"query": "valid", "max_chunks_per_document": 0},
        {"query": "valid", "max_chunks_per_document": 51},
        {"query": "valid", "max_chunks_per_budget": 2},
        {"query": "valid", "collections": ["historical_budget"]},
        {"query": "valid", "filters": {"document_types": []}},
        {"query": "valid", "filters": {"document_types": ["   "]}},
        {"query": "valid", "filters": {"tech_stack": []}},
        {"query": "valid", "filters": {"tech_stack": ["   "]}},
        {"query": "valid", "unexpected": 1},
        {"query": "valid", "filters": {"unknown_filter": "x"}},
        {"query": "valid", "filters": {"client_sector": "finance"}},
        {"query": "valid", "filters": {"chunk_type": "budget_component"}},
        {"query": "valid", "filters": {"client_sectors": ["gaming"]}},
        {"query": "valid", "filters": {"main_technology": "   "}},
        {"query": "valid", "filters": {"year_min": 2025, "year_max": 2024}},
    ],
    ids=[
        "empty-query",
        "whitespace-query",
        "k-zero",
        "k-above-max",
        "unsupported-mode",
        "invalid-rerank-string",
        "invalid-rerank-int",
        "invalid-transform-string",
        "invalid-transform-int",
        "invalid-routing-string",
        "invalid-routing-int",
        "invalid-temporal-decay-string",
        "invalid-temporal-decay-int",
        "unexposed-reference-date-rejected",
        "distance-threshold-negative",
        "distance-threshold-above-max",
        "max-chunks-per-document-zero",
        "max-chunks-per-document-above-max",
        "legacy-max-chunks-per-budget",
        "removed-collections",
        "empty-document-types",
        "blank-document-type-entry",
        "empty-tech-stack",
        "blank-tech-stack-entry",
        "extra-field",
        "extra-filter-field",
        "removed-singular-client-sector",
        "removed-singular-chunk-type",
        "invalid-filter-literal",
        "blank-filter-string",
        "inverted-year-range",
    ],
)
def test_search_rejects_invalid_payload_with_422(payload: dict[str, Any]) -> None:
    """
    GIVEN an invalid search payload
    WHEN POST /api/v1/search is called
    THEN HTTP 422 is returned before calling the embedder or repository.

    :param payload: Invalid JSON request body.
    """
    embedder, repository = make_search_doubles()

    for client in _build_client(embedder=embedder, repository=repository):
        response = client.post(_URL, json=payload)

    assert response.status_code == 422
    embedder.embed_one.assert_not_called()
    repository.search_by_cosine_distance.assert_not_called()
    repository.search_hybrid.assert_not_called()


def test_search_hybrid_mode_forwards_request_and_records_mode_telemetry() -> None:
    """
    GIVEN a POST /api/v1/search request with mode='hybrid' and an FTS-only match (distance=None)
    WHEN the request succeeds
    THEN search_hybrid runs, HTTP 200 returns mode='hybrid' with score and nullable distance, and telemetry records mode.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=77,
                document_id=5,
                source_path="budgets/hc-1.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "HC-1"},
                chunk_type="budget_component",
                content="HL7 FHIR R4 patient mapping",
                metadata={"chunk_id": "HC-1::FHIR"},
                distance=None,
                score=1.0 / 61.0,
            ),
        ],
    )

    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(embedder=embedder, repository=repository):
            with capture_logs() as logs:
                response = client.post(_URL, json={"query": "HL7 FHIR R4", "k": 3, "mode": "hybrid", "rerank": False, "routing": False})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert body["low_confidence"] is False
    assert body["results"][0]["chunk_id"] == 77
    assert body["results"][0]["distance"] is None
    assert body["results"][0]["score"] == pytest.approx(1.0 / 61.0)
    assert body["results"][0]["source_path"] == "budgets/hc-1.json"
    repository.search_by_cosine_distance.assert_not_called()
    repository.search_hybrid.assert_awaited_once_with(
        "HL7 FHIR R4",
        [0.1] * EMBEDDING_DIMENSIONS,
        k=20,
        filters=None,
        distance_threshold=0.6,
        iterative_scan="strict_order",
        ef_search=40,
        rrf_k=60,
    )

    recorded_attrs = span_attrs(mock_span)
    assert recorded_attrs["search.mode"] == "hybrid"
    assert recorded_attrs["search.ef_search"] == 40
    assert recorded_attrs["search.low_confidence"] is False
    assert next(e for e in logs if e["event"] == "search_query_started")["mode"] == "hybrid"
    completed_log = next(e for e in logs if e["event"] == "search_query_completed")
    assert completed_log["mode"] == "hybrid"
    assert completed_log["low_confidence"] is False
    assert "HL7 FHIR R4" not in str(logs)


def test_unversioned_search_route_returns_404() -> None:
    """
    GIVEN the FastAPI application
    WHEN POST /search (unversioned) is called
    THEN HTTP 404 is returned.
    """
    with TestClient(create_app(settings=Settings(app_env=Environment.TEST))) as client:
        response = client.post("/search", json={"query": "OAuth2"})
    assert response.status_code == 404


def test_search_returns_503_when_db_pool_is_uninitialized() -> None:
    """
    GIVEN an application with db_pool=None
    WHEN POST /api/v1/search is called
    THEN HTTP 503 is returned by the ConnectionError handler.
    """
    with TestClient(create_app(settings=Settings(app_env=Environment.TEST))) as client:
        response = client.post(_URL, json={"query": "OAuth2"})
    assert response.status_code == 503


def test_search_returns_503_when_embedder_is_none() -> None:
    """
    GIVEN get_embedder returning None
    WHEN POST /api/v1/search is called
    THEN HTTP 503 is returned with a generic message.
    """
    _, repository = make_search_doubles()
    for client in _build_client(embedder=None, repository=repository):
        with capture_logs() as logs:
            response = client.post(_URL, json={"query": "OAuth2", "mode": "hybrid"})
    assert response.status_code == 503
    assert "not available" in response.json()["detail"].lower()
    failed_log = next(entry for entry in logs if entry["event"] == "search_query_failed")
    assert failed_log["mode"] == "hybrid"
    assert failed_log["reason"] == "embedder_unavailable"


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (
            RateLimitError("rate limited secret", response=httpx.Response(429, request=_REQUEST), body=None),
            503,
        ),
        (
            APIConnectionError(message="upstream secret", request=_REQUEST),
            502,
        ),
        (
            psycopg.OperationalError("postgres dsn secret"),
            503,
        ),
        (
            RuntimeError("internal stack secret"),
            500,
        ),
    ],
    ids=["rate-limit-503", "api-error-502", "psycopg-503", "unexpected-500"],
)
def test_search_maps_upstream_and_db_errors_to_sanitized_responses(
    exc: Exception,
    expected_status: int,
) -> None:
    """
    GIVEN an exception raised during embedding or repository search
    WHEN POST /api/v1/search is called
    THEN the mapped HTTP status is returned and raw exception text is never exposed.

    :param exc: Simulated exception.
    :param expected_status: Expected sanitized HTTP status code.
    """
    embedder, repository = make_search_doubles(
        embed_error=None if isinstance(exc, psycopg.Error) else exc,
        search_error=exc if isinstance(exc, psycopg.Error) else None,
    )

    for client in _build_client(embedder=embedder, repository=repository):
        with capture_logs() as logs:
            response = client.post(_URL, json={"query": "OAuth2"})

    assert response.status_code == expected_status
    assert "secret" not in response.json()["detail"].lower()
    failed_log = next(entry for entry in logs if entry["event"] == "search_query_failed")
    assert failed_log["mode"] == "vector"


def test_search_rerank_override_records_scores_and_telemetry() -> None:
    """
    GIVEN a POST /api/v1/search request with rerank=True and an offline StubReranker
    WHEN the request succeeds
    THEN results are reordered by rerank_score, response reports reranked=True, and span/logs record rerank telemetry.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=10,
                document_id=1,
                source_path="budgets/bud-1.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "BUD-1"},
                chunk_type="budget_component",
                content="Generic middleware layer",
                metadata={},
                distance=0.15,
            ),
            ChunkMatch(
                id=20,
                document_id=2,
                source_path="budgets/bud-2.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "BUD-2"},
                chunk_type="budget_component",
                content="HL7 FHIR R4 patient mapping",
                metadata={},
                distance=0.35,
            ),
        ],
    )
    stub = StubReranker(scores_by_substring={"FHIR": 5.5, "Generic": -1.2})
    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(embedder=embedder, repository=repository, reranker=stub):
            with capture_logs() as logs:
                response = client.post(_URL, json={"query": "HL7 FHIR R4", "k": 2, "rerank": True})

    assert response.status_code == 200
    body = response.json()
    assert body["reranked"] is True
    assert isinstance(body["rerank_time_ms"], int)
    assert body["rerank_time_ms"] >= 0
    assert [item["chunk_id"] for item in body["results"]] == [20, 10]
    assert [item["rerank_score"] for item in body["results"]] == pytest.approx([5.5, -1.2])

    recorded_attrs = span_attrs(mock_span)
    assert recorded_attrs["search.rerank"] is True
    assert recorded_attrs["search.rerank_time_ms"] == body["rerank_time_ms"]

    started_log = next(entry for entry in logs if entry["event"] == "search_query_started")
    completed_log = next(entry for entry in logs if entry["event"] == "search_query_completed")
    assert started_log["rerank"] is True
    assert completed_log["rerank"] is True
    assert completed_log["rerank_time_ms"] == body["rerank_time_ms"]


def test_search_returns_503_when_rerank_requested_without_reranker() -> None:
    """
    GIVEN a SemanticRetriever without a reranker
    WHEN POST /api/v1/search is called with rerank=True
    THEN HTTP 503 is returned and search_query_failed logs reason='reranker_unavailable'.
    """
    embedder, repository = make_search_doubles()
    retriever = SemanticRetriever(repository=repository, embedder=embedder, reranker=None)

    for client in _build_client(retriever=retriever):
        with capture_logs() as logs:
            response = client.post(_URL, json={"query": "OAuth2", "rerank": True})

    assert response.status_code == 503
    assert "reranker" in response.json()["detail"].lower()
    failed_log = next(entry for entry in logs if entry["event"] == "search_query_failed")
    assert failed_log["reason"] == "reranker_unavailable"


def test_search_transform_fails_open_when_query_transformer_is_none() -> None:
    """
    GIVEN transform=True and get_query_transformer returning None (no chat LLM keys)
    WHEN POST /api/v1/search is called
    THEN it logs query_transform_skipped and executes passthrough search returning HTTP 200.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=10,
                document_id=1,
                source_path="budgets/bud-1.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "BUD-1"},
                chunk_type="budget_component",
                content="OAuth2 SSO module",
                metadata={},
                distance=0.12,
            )
        ]
    )

    for client in _build_client(embedder=embedder, repository=repository, query_transformer=None):
        with capture_logs() as logs:
            response = client.post(_URL, json={"query": "How much does enterprise authentication cost", "transform": True})

    assert response.status_code == 200
    body = response.json()
    assert body["transform_technique_used"] == "passthrough"
    assert body["sub_queries"] == []
    assert body["transform_time_ms"] == 0
    skipped = [entry for entry in logs if entry.get("event") == "query_transform_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["reason"] == "credentials_unconfigured"


@pytest.mark.parametrize(
    ("technique", "sub_queries", "expected_fusion", "expected_order"),
    [
        (
            "expansion",
            ["enterprise SSO auth", "OAuth2 identity provider"],
            "rrf",
            [20, 10],
        ),
        (
            "decomposition",
            ["OAuth2 SSO login", "Stripe recurring billing"],
            "round_robin",
            [10, 20],
        ),
    ],
    ids=["expansion_uses_rrf", "decomposition_uses_round_robin"],
)
def test_search_transform_dispatches_strategy_aware_fusion_and_telemetry(
    technique: str,
    sub_queries: list[str],
    expected_fusion: str,
    expected_order: list[int],
) -> None:
    """
    GIVEN transform=True and a QueryTransformer returning expansion or decomposition sub-queries
    WHEN POST /api/v1/search executes with reranking enabled
    THEN expansion uses RRF, decomposition uses round-robin, reranking scores request.query, and telemetry stays non-PII.

    :param technique: Transformation technique returned by stubbed QueryTransformer.
    :param sub_queries: Sub-queries returned by stubbed QueryTransformer.
    :param expected_fusion: Expected fusion_strategy telemetry value.
    :param expected_order: Expected chunk_id order before rerank or after stubbed rerank.
    """
    embedder, repository = make_search_doubles()
    embedder.embed_many = AsyncMock(return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS])
    repository.search_by_cosine_distance = AsyncMock(
        side_effect=[
            (
                [
                    ChunkMatch(
                        id=10,
                        document_id=1,
                        source_path="budgets/bud-1.json",
                        document_type="historical_budget",
                        document_metadata={},
                        chunk_type="budget_component",
                        content="auth login module",
                        metadata={},
                        distance=0.10,
                    ),
                    ChunkMatch(
                        id=20,
                        document_id=2,
                        source_path="budgets/bud-2.json",
                        document_type="historical_budget",
                        document_metadata={},
                        chunk_type="budget_component",
                        content="shared identity service",
                        metadata={},
                        distance=0.25,
                    ),
                ],
                None,
            ),
            (
                [
                    ChunkMatch(
                        id=20,
                        document_id=2,
                        source_path="budgets/bud-2.json",
                        document_type="historical_budget",
                        document_metadata={},
                        chunk_type="budget_component",
                        content="shared identity service",
                        metadata={},
                        distance=0.15,
                    ),
                ],
                None,
            ),
        ]
    )
    stub_transformer = AsyncMock(spec=QueryTransformer)
    stub_transformer.transform = AsyncMock(
        return_value=QueryTransformResult(
            technique=technique,  # type: ignore[arg-type]
            sub_queries=sub_queries,
            transform_time_ms=12,
        )
    )
    stub_reranker = StubReranker(
        scores_by_substring=(
            {"shared": 4.0, "auth": 1.0} if expected_order == [20, 10] else {"auth": 4.0, "shared": 1.0}
        )
    )
    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(
            embedder=embedder,
            repository=repository,
            reranker=stub_reranker,
            query_transformer=stub_transformer,
        ):
            with capture_logs() as logs:
                response = client.post(
                    _URL,
                    json={
                        "query": "Estimate portal authentication and billing integration",
                        "k": 2,
                        "rerank": True,
                        "transform": True,
                    },
                )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "Estimate portal authentication and billing integration"
    assert body["transform_technique_used"] == technique
    assert body["sub_queries"] == sub_queries
    assert body["transform_time_ms"] == 12
    assert body["search_time_ms"] >= 12
    assert [item["chunk_id"] for item in body["results"]] == expected_order
    assert all(item["score"] is None for item in body["results"])
    assert stub_reranker.calls[0][0] == "Estimate portal authentication and billing integration"

    attrs = span_attrs(mock_span)
    assert attrs["search.transform"] is True
    assert attrs["search.transform_technique"] == technique
    assert attrs["search.sub_query_count"] == len(sub_queries)
    assert attrs["search.transform_time_ms"] == 12
    assert attrs["search.fusion_strategy"] == expected_fusion

    completed = next(entry for entry in logs if entry["event"] == "search_query_completed")
    assert completed["transform"] is True
    assert completed["transform_technique_used"] == technique
    assert completed["sub_query_count"] == len(sub_queries)
    assert completed["fusion_strategy"] == expected_fusion
    assert "Estimate portal authentication" not in str(logs)
    for sub in sub_queries:
        assert sub not in str(logs)


def test_search_transform_single_subquery_normalizes_response_query() -> None:
    """
    GIVEN a QueryTransformer returning a single rewritten sub-query under decomposition
    WHEN POST /api/v1/search runs
    THEN SearchResponse.query preserves the caller's original query while recording sub_queries and fusion_strategy='none'.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=55,
                document_id=5,
                source_path="budgets/bud-5.json",
                document_type="historical_budget",
                document_metadata={},
                chunk_type="budget_component",
                content="React FastAPI auth portal",
                metadata={},
                distance=0.14,
            )
        ]
    )
    stub_transformer = AsyncMock(spec=QueryTransformer)
    stub_transformer.transform = AsyncMock(
        return_value=QueryTransformResult(
            technique="decomposition",
            sub_queries=["React FastAPI PostgreSQL authentication portal"],
            transform_time_ms=7,
        )
    )

    for client in _build_client(embedder=embedder, repository=repository, query_transformer=stub_transformer):
        with capture_logs() as logs:
            response = client.post(
                _URL,
                json={"query": "React, FastAPI, PostgreSQL auth portal", "transform": True},
            )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "React, FastAPI, PostgreSQL auth portal"
    assert body["transform_technique_used"] == "decomposition"
    assert body["sub_queries"] == ["React FastAPI PostgreSQL authentication portal"]
    assert body["transform_time_ms"] == 7
    assert body["search_time_ms"] >= 7
    completed = next(entry for entry in logs if entry["event"] == "search_query_completed")
    assert completed["fusion_strategy"] == "none"


def test_search_explicit_document_types_bypass_routing_when_disabled_and_rejects_unknown() -> None:
    """
    GIVEN routing_enabled=False and explicit filters.document_types
    WHEN POST /api/v1/search is called with a valid DocumentType vs an unsupported value
    THEN valid document_types run Level 0 routing at 0ms without calling QueryRouter and unknown types fail with HTTP 422.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=81,
                document_id=9,
                source_path="data/samples/transcripts_sample.json#TR-1",
                document_type="meeting_transcript",
                document_metadata={"transcript_id": "TR-1"},
                chunk_type="transcript_topic",
                content="Kickoff call notes",
                metadata={},
                distance=0.18,
            )
        ]
    )
    stub_router = AsyncMock(spec=QueryRouter)
    settings = Settings(app_env=Environment.TEST, routing_enabled=False)

    for client in _build_client(
        embedder=embedder,
        repository=repository,
        query_router=stub_router,
        settings=settings,
    ):
        resp_explicit = client.post(
            _URL,
            json={"query": "kickoff call", "filters": {"document_types": ["meeting_transcript"]}},
        )
        resp_unknown_dt = client.post(
            _URL,
            json={"query": "custom note", "filters": {"document_types": ["legacy_note"]}},
        )

    stub_router.route.assert_not_called()
    assert resp_explicit.status_code == 200
    body_explicit = resp_explicit.json()
    assert body_explicit["routing_level"] == "explicit"
    assert body_explicit["document_types_searched"] == ["meeting_transcript"]
    assert body_explicit["routing_time_ms"] == 0
    assert body_explicit["results"][0]["document_type"] == "meeting_transcript"
    assert repository.search_by_cosine_distance.await_args_list[0].kwargs["filters"] == SearchFilters(
        document_types=["meeting_transcript"]
    )
    assert resp_unknown_dt.status_code == 422


def test_search_routing_enabled_without_llm_keys_uses_rules_or_skips_to_fallback() -> None:
    """
    GIVEN routing_enabled=True and query_router=None
    WHEN POST /api/v1/search runs on a rule-matched query vs an unmatched query
    THEN Level 1 rules resolve deterministically and unmatched queries log query_routing_skipped and search all document types.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=12,
                document_id=2,
                source_path="budgets/bud-2.json",
                document_type="historical_budget",
                document_metadata={},
                chunk_type="budget_component",
                content="SAP integration budget",
                metadata={},
                distance=0.14,
            )
        ]
    )
    settings = Settings(app_env=Environment.TEST, routing_enabled=True)

    for client in _build_client(embedder=embedder, repository=repository, query_router=None, settings=settings):
        with capture_logs() as logs_rules:
            resp_rules = client.post(_URL, json={"query": "how much did SAP cost"})
        with capture_logs() as logs_fallback:
            resp_fallback = client.post(_URL, json={"query": "RBAC tenant isolation"})

    assert resp_rules.status_code == 200
    assert resp_rules.json()["routing_level"] == "rules"
    assert resp_rules.json()["document_types_searched"] == ["historical_budget"]
    assert any(
        e["event"] == "query_routing_completed"
        and e["level"] == "rules"
        and e["document_types"] == ["historical_budget"]
        for e in logs_rules
    )

    assert resp_fallback.status_code == 200
    assert resp_fallback.json()["routing_level"] == "fallback"
    assert resp_fallback.json()["document_types_searched"] == [
        "historical_budget",
        "meeting_transcript",
        "technical_doc",
    ]
    assert repository.search_by_cosine_distance.await_count == 4  # 1 from rules + 3 from all-types fallback
    assert any(
        e["event"] == "query_routing_skipped" and e["reason"] == "credentials_unconfigured"
        for e in logs_fallback
    )


def test_search_runs_routing_and_transform_concurrently_with_non_pii_telemetry() -> None:
    """
    GIVEN routing_enabled=True, transform=True, and stubbed QueryRouter + QueryTransformer
    WHEN POST /api/v1/search executes
    THEN both run concurrently, SearchResponse includes routing fields, and logs/spans exclude routing_reason and query.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=31,
                document_id=4,
                source_path="docs/arch.json",
                document_type="technical_doc",
                document_metadata={},
                chunk_type="doc_section",
                content="SSO architecture spec",
                metadata={},
                distance=0.12,
            )
        ]
    )
    embedder.embed_many = AsyncMock(return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS])
    stub_transformer = AsyncMock(spec=QueryTransformer)
    stub_transformer.transform = AsyncMock(
        return_value=QueryTransformResult(
            technique="expansion",
            sub_queries=["SSO enterprise auth", "SAML identity federation"],
            transform_time_ms=10,
        )
    )
    stub_router = AsyncMock(spec=QueryRouter)
    stub_router.route = AsyncMock(
        return_value=RoutingDecision(
            targets=["technical_doc"],
            level="classifier",
            reason="Secret diagnostic routing reason that must never leak to logs.",
            routing_time_ms=8,
        )
    )
    settings = Settings(app_env=Environment.TEST, routing_enabled=True)
    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(
            embedder=embedder,
            repository=repository,
            query_transformer=stub_transformer,
            query_router=stub_router,
            settings=settings,
        ):
            with capture_logs() as logs:
                response = client.post(
                    _URL,
                    json={"query": "SSO identity federation architecture", "transform": True},
                )

    assert response.status_code == 200
    body = response.json()
    assert body["routing_level"] == "classifier"
    assert body["document_types_searched"] == ["technical_doc"]
    assert body["routing_reason"] == "Secret diagnostic routing reason that must never leak to logs."
    assert body["routing_time_ms"] == 8
    assert body["transform_technique_used"] == "expansion"

    attrs = span_attrs(mock_span)
    assert attrs["search.routing_enabled"] is True
    assert attrs["search.routing_level"] == "classifier"
    assert attrs["search.document_types_searched"] == ("technical_doc",)
    assert attrs["search.routing_time_ms"] == 8
    assert "Secret diagnostic routing reason" not in str(attrs)

    completed = next(entry for entry in logs if entry["event"] == "search_query_completed")
    assert completed["routing_level"] == "classifier"
    assert completed["document_types_searched"] == ["technical_doc"]
    assert completed["routing_time_ms"] == 8
    assert "Secret diagnostic routing reason" not in str(logs)
    assert "SSO identity federation" not in str(logs)


@pytest.mark.parametrize(
    ("routing_default", "routing_override", "expected_level", "expected_types"),
    [
        (False, True, "rules", ["historical_budget"]),
        (True, False, "none", []),
    ],
    ids=["routing-override-true", "routing-override-false"],
)
def test_search_routing_override_toggles_routing_and_telemetry(
    routing_default: bool,
    routing_override: bool,
    expected_level: str,
    expected_types: list[str],
) -> None:
    """
    GIVEN routing_enabled default and per-request routing override
    WHEN POST /api/v1/search executes without filters.document_types
    THEN routing override controls Level 1-3 execution and search.routing_enabled telemetry.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=12,
                document_id=2,
                source_path="budgets/bud-2.json",
                document_type="historical_budget",
                document_metadata={"year": 2025},
                chunk_type="budget_component",
                content="SAP integration budget",
                metadata={},
                distance=0.14,
            )
        ],
        filtered_candidates=4 if routing_override else None,
    )
    settings = Settings(app_env=Environment.TEST, routing_enabled=routing_default)
    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(embedder=embedder, repository=repository, settings=settings):
            response = client.post(
                _URL,
                json={"query": "how much did SAP cost", "routing": routing_override},
            )

    assert response.status_code == 200
    body = response.json()
    assert body["routing_level"] == expected_level
    assert body["document_types_searched"] == expected_types
    attrs = span_attrs(mock_span)
    assert attrs["search.routing_enabled"] is routing_override


def test_search_temporal_decay_and_filtered_candidates_telemetry() -> None:
    """
    GIVEN temporal_decay=True and active filters returning filtered_candidates=5
    WHEN POST /api/v1/search runs
    THEN response returns temporal_decay_applied=True, non-null final_score, filtered_candidates, and span/log totals.
    """
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=10,
                document_id=1,
                source_path="budgets/old.json",
                document_type="historical_budget",
                document_metadata={"year": 2020},
                chunk_type="budget_component",
                content="Legacy Python auth",
                metadata={"tech_stack": ["python"]},
                distance=0.18,
            ),
            ChunkMatch(
                id=20,
                document_id=2,
                source_path="budgets/new.json",
                document_type="historical_budget",
                document_metadata={"year": 2025},
                chunk_type="budget_component",
                content="Modern Python auth",
                metadata={"tech_stack": ["python"]},
                distance=0.22,
            ),
        ],
        filtered_candidates=5,
    )
    mock_tracer, mock_span = make_mock_tracer()

    with patch.object(search_execution, "_TRACER", mock_tracer):
        for client in _build_client(embedder=embedder, repository=repository):
            with capture_logs() as logs:
                response = client.post(
                    _URL,
                    json={
                        "query": "Python authentication",
                        "routing": False,
                        "temporal_decay": True,
                        "filters": {"tech_stack": ["python"]},
                    },
                )

    assert response.status_code == 200
    body = response.json()
    assert body["temporal_decay_applied"] is True
    assert body["filtered_candidates"] == {"all": 5}
    assert [item["chunk_id"] for item in body["results"]] == [20, 10]
    assert all(item["final_score"] is not None for item in body["results"])
    assert body["results"][0]["distance"] == pytest.approx(0.22)

    attrs = span_attrs(mock_span)
    assert attrs["search.temporal_decay"] is True
    assert attrs["search.temporal_decay_applied"] is True
    assert attrs["search.filtered_candidates_total"] == 5

    started = next(entry for entry in logs if entry["event"] == "search_query_started")
    completed = next(entry for entry in logs if entry["event"] == "search_query_completed")
    assert started["temporal_decay"] is True
    assert completed["temporal_decay"] is True
    assert completed["temporal_decay_applied"] is True
    assert completed["filtered_candidates_total"] == 5
    assert "python" not in str(logs).lower() or "python" not in str(completed)


def test_search_selective_filter_zero_matches_reports_zero_cardinality_and_no_decay() -> None:
    """
    GIVEN active filters matching zero chunks in PostgreSQL
    WHEN POST /api/v1/search runs with temporal_decay=True
    THEN HTTP 200 returns results=[], low_confidence=True, temporal_decay_applied=False, and filtered_candidates={'all': 0}.
    """
    embedder, repository = make_search_doubles(matches=[], filtered_candidates=0)

    for client in _build_client(embedder=embedder, repository=repository):
        response = client.post(
            _URL,
            json={
                "query": "Rust blockchain module",
                "routing": False,
                "temporal_decay": True,
                "filters": {"tech_stack": ["rust"]},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["results"] == []
    assert body["low_confidence"] is True
    assert body["reranked"] is False
    assert body["temporal_decay_applied"] is False
    assert body["filtered_candidates"] == {"all": 0}
