# tests/api/test_search_router.py
"""HTTP router tests for ``POST /api/v1/search``."""

# --- Python Standard Library ---
from collections.abc import Generator
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from fastapi.testclient import TestClient
import httpx
from openai import APIConnectionError, RateLimitError
import psycopg
import pytest
from structlog.testing import capture_logs

# --- App modules ---
from aie_estimator.dependencies import get_embedder, get_vector_store_repository
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkMatch,
    VectorStoreRepository,
)
from aie_estimator.server import create_app
from aie_estimator.settings import Environment, Settings

_URL: Final[str] = "/api/v1/search"
_REQUEST: Final[httpx.Request] = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def _build_client(
    *,
    embedder: Any,
    repository: Any,
) -> Generator[TestClient]:
    """Yield a FastAPI ``TestClient`` with overridden embedder and vector store dependencies."""
    app = create_app(settings=Settings(app_env=Environment.TEST))
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store_repository] = lambda: repository
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_search_returns_ranked_results_and_logs_without_raw_query() -> None:
    """
    GIVEN a populated vector repository and a valid query
    WHEN POST /api/v1/search is called
    THEN HTTP 200 returns ranked results and telemetry excludes raw query text, vectors, and chunk content.
    """
    embedder = MagicMock()
    embedder.embed_one = AsyncMock(return_value=[0.1] * EMBEDDING_DIMENSIONS)
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(
        return_value=[
            ChunkMatch(
                id=42,
                document_id=7,
                chunk_type="budget_component",
                content="Secret chunk body text",
                metadata={"chunk_id": "BUD-1::AUTH"},
                distance=0.12,
            ),
            ChunkMatch(
                id=99,
                document_id=8,
                chunk_type="budget_segment",
                content="Another chunk body",
                metadata={},
                distance=0.34,
            ),
        ]
    )

    for client in _build_client(embedder=embedder, repository=repository):
        with capture_logs() as logs:
            response = client.post(_URL, json={"query": "OAuth2 fintech portal", "k": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "OAuth2 fintech portal"
    assert body["k"] == 2
    assert isinstance(body["search_time_ms"], int)
    assert [item["chunk_id"] for item in body["results"]] == [42, 99]
    assert body["results"][0]["distance"] == pytest.approx(0.12)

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
    embedder = MagicMock()
    embedder.embed_one = AsyncMock(return_value=[0.0] * EMBEDDING_DIMENSIONS)
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(return_value=[])

    for client in _build_client(embedder=embedder, repository=repository):
        response = client.post(_URL, json={"query": "empty corpus check"})

    assert response.status_code == 200
    body = response.json()
    assert body["k"] == 5
    assert body["results"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "valid", "k": 0},
        {"query": "valid", "k": 51},
        {"query": "valid", "unexpected": 1},
    ],
    ids=["empty-query", "whitespace-query", "k-zero", "k-above-max", "extra-field"],
)
def test_search_rejects_invalid_payload_with_422(payload: dict[str, Any]) -> None:
    """
    GIVEN an invalid search payload
    WHEN POST /api/v1/search is called
    THEN HTTP 422 is returned before calling the embedder or repository.

    :param payload: Invalid JSON request body.
    """
    embedder = MagicMock()
    embedder.embed_one = AsyncMock()
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock()

    for client in _build_client(embedder=embedder, repository=repository):
        response = client.post(_URL, json=payload)

    assert response.status_code == 422
    embedder.embed_one.assert_not_called()
    repository.search_by_cosine_distance.assert_not_called()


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
    repository = MagicMock(spec=VectorStoreRepository)
    for client in _build_client(embedder=None, repository=repository):
        response = client.post(_URL, json={"query": "OAuth2"})
    assert response.status_code == 503
    assert "not available" in response.json()["detail"].lower()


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
    embedder = MagicMock()
    repository = MagicMock(spec=VectorStoreRepository)
    if isinstance(exc, psycopg.Error):
        embedder.embed_one = AsyncMock(return_value=[0.1] * EMBEDDING_DIMENSIONS)
        repository.search_by_cosine_distance = AsyncMock(side_effect=exc)
    else:
        embedder.embed_one = AsyncMock(side_effect=exc)
        repository.search_by_cosine_distance = AsyncMock()

    for client in _build_client(embedder=embedder, repository=repository):
        response = client.post(_URL, json={"query": "OAuth2"})

    assert response.status_code == expected_status
    assert "secret" not in response.json()["detail"].lower()
