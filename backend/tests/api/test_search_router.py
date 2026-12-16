# tests/api/test_search_router.py
"""HTTP router tests for ``POST /api/v1/search``."""

# --- Python Standard Library ---
from collections.abc import Generator
from typing import Any, Final
from unittest.mock import patch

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
    get_reranker,
    get_semantic_retriever,
    get_vector_store_repository,
)
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkMatch,
)
from aie_estimator.generation.rag.retriever import SemanticRetriever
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
) -> Generator[TestClient]:
    """Yield a FastAPI ``TestClient`` with overridden search dependencies."""
    app = create_app(settings=Settings(app_env=Environment.TEST))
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
                        "distance_threshold": 0.45,
                        "max_chunks_per_budget": 1,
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
        {"query": "valid", "distance_threshold": -0.1},
        {"query": "valid", "distance_threshold": 2.5},
        {"query": "valid", "max_chunks_per_budget": 0},
        {"query": "valid", "max_chunks_per_budget": 51},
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
        "distance-threshold-negative",
        "distance-threshold-above-max",
        "max-chunks-per-budget-zero",
        "max-chunks-per-budget-above-max",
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
                response = client.post(_URL, json={"query": "HL7 FHIR R4", "k": 3, "mode": "hybrid"})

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
