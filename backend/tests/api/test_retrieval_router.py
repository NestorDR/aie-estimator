# tests/api/test_retrieval_router.py
"""FastAPI ASGI integration tests for ``POST /api/v1/retrieval/search``."""

# --- Python Standard Library ---
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final
from unittest.mock import AsyncMock

# --- Third Party Libraries ---
from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

# --- App modules ---
from aie_estimator.api.rag.rate_limiting import RateLimiter
from aie_estimator.dependencies import (
    get_embedder,
    get_query_transformer,
    get_rate_limiter,
    get_reranker,
    get_settings,
    get_vector_store_repository,
)
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkMatch,
)
from aie_estimator.generation.rag.query_transform import QueryTransformResult, QueryTransformer
from aie_estimator.server import create_app
from aie_estimator.settings import Environment, Settings
from tests.conftest import StubReranker, make_search_doubles

_URL: Final[str] = "/api/v1/retrieval/search"
_LEGACY_SEARCH_URL: Final[str] = "/api/v1/search"


@contextmanager
def _build_client(
    *,
    retrieval_key: str | None = "ret-valid-key",
    estimate_key: str | None = "est-valid-key",
    retrieval_limit: int = 120,
    limiter: RateLimiter | None = None,
    reranker: Any = None,
    query_transformer: Any = None,
) -> Iterator[TestClient]:
    """
    Yield a ``TestClient`` configured with isolated retrieval security and in-memory rate limiting.

    :param retrieval_key: Expected ``RETRIEVAL_API_KEY`` secret string or ``None``.
    :param estimate_key: Expected ``ESTIMATE_API_KEY`` secret string or ``None``.
    :param retrieval_limit: Per-minute retrieval rate limit ceiling.
    :param limiter: Optional shared ``RateLimiter`` instance.

    :return: Context manager yielding active ``TestClient``.
    """
    settings = Settings(
        app_env=Environment.TEST,
        retrieval_api_key=SecretStr(retrieval_key) if retrieval_key is not None else None,
        estimate_api_key=SecretStr(estimate_key) if estimate_key is not None else None,
        retrieval_rate_limit_per_minute=retrieval_limit,
    )
    embedder, repository = make_search_doubles(
        matches=[
            ChunkMatch(
                id=11,
                document_id=3,
                source_path="budgets/bud-11.json",
                document_type="historical_budget",
                document_metadata={"budget_id": "BUD-11"},
                chunk_type="budget_component",
                content="OAuth2 SSO module effort",
                metadata={},
                distance=0.14,
            )
        ]
    )
    active_limiter = limiter if limiter is not None else RateLimiter(redis_client=None, window_seconds=60)
    app = create_app(settings=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store_repository] = lambda: repository
    app.dependency_overrides[get_rate_limiter] = lambda: active_limiter
    app.dependency_overrides[get_query_transformer] = lambda: query_transformer
    if reranker is not None:
        app.dependency_overrides[get_reranker] = lambda: reranker
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_retrieval_search_succeeds_with_valid_key_and_echoes_request_id() -> None:
    """
    GIVEN a valid RETRIEVAL_API_KEY in X-API-Key
    WHEN POST /api/v1/retrieval/search is called
    THEN HTTP 200 returns ranked results, low_confidence flag, and echoed X-Request-ID.
    """
    with _build_client() as client:
        response = client.post(
            _URL,
            headers={"X-API-Key": "ret-valid-key", "X-Request-ID": "req-ret-1"},
            json={"query": "OAuth2 SSO module", "k": 3},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-ret-1"
    body = response.json()
    assert body["low_confidence"] is False
    assert [item["chunk_id"] for item in body["results"]] == [11]
    assert isinstance(body["search_time_ms"], int)


@pytest.mark.parametrize(
    ("headers", "retrieval_key"),
    [
        ({}, "ret-valid-key"),
        ({"X-API-Key": "wrong-key"}, "ret-valid-key"),
        ({"X-API-Key": "ascii-caller-key"}, "café-server-key"),
        ({"X-API-Key": "est-valid-key"}, "ret-valid-key"),
        ({"X-API-Key": "ret-valid-key"}, None),
    ],
    ids=["missing_header", "wrong_key", "non_ascii_key", "cross_endpoint_estimate_key", "unset_server_key"],
)
def test_retrieval_search_fails_closed_with_401(
    headers: dict[str, str],
    retrieval_key: str | None,
) -> None:
    """
    GIVEN missing, invalid, non-ASCII, cross-endpoint, or unset retrieval API keys
    WHEN POST /api/v1/retrieval/search is called
    THEN HTTP 401 with WWW-Authenticate: X-API-Key is returned.

    :param headers: Request headers dictionary.
    :param retrieval_key: Server-configured retrieval API key or ``None``.
    """
    with _build_client(retrieval_key=retrieval_key) as client:
        response = client.post(_URL, headers=headers, json={"query": "OAuth2"})

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "X-API-Key"


def test_retrieval_search_enforces_rate_limit_and_skips_bucket_on_401() -> None:
    """
    GIVEN retrieval_rate_limit_per_minute=2
    WHEN unauthenticated requests fail with 401 and authenticated requests exceed 2
    THEN 401 calls do not exhaust the bucket and the 3rd authenticated call returns 429 + Retry-After.
    """
    limiter = RateLimiter(redis_client=None, window_seconds=60)
    with _build_client(retrieval_limit=2, limiter=limiter) as client:
        unauth = client.post(_URL, headers={"X-API-Key": "bad-key"}, json={"query": "OAuth2"})
        assert unauth.status_code == 401

        first = client.post(_URL, headers={"X-API-Key": "ret-valid-key"}, json={"query": "OAuth2"})
        second = client.post(_URL, headers={"X-API-Key": "ret-valid-key"}, json={"query": "OAuth2"})
        third = client.post(_URL, headers={"X-API-Key": "ret-valid-key"}, json={"query": "OAuth2"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert int(third.headers["Retry-After"]) >= 1
    body: dict[str, Any] = third.json()
    assert body["detail"] == "Rate limit exceeded."
    assert body["limit"] == "2/minute"
    assert body["retry_after_seconds"] >= 1


def test_legacy_unauthenticated_search_route_remains_operational() -> None:
    """
    GIVEN existing POST /api/v1/search route
    WHEN called without X-API-Key
    THEN it continues to return HTTP 200 with its unmodified contract.
    """
    with _build_client() as client:
        response = client.post(_LEGACY_SEARCH_URL, json={"query": "OAuth2"})

    assert response.status_code == 200
    assert response.json()["results"][0]["chunk_id"] == 11


def test_retrieval_search_supports_rerank_override() -> None:
    """
    GIVEN a valid RETRIEVAL_API_KEY and StubReranker wired via get_reranker
    WHEN POST /api/v1/retrieval/search is called with rerank=True
    THEN HTTP 200 returns reranked=True, non-negative rerank_time_ms, and populated rerank_score.
    """
    stub = StubReranker(scores_by_substring={"OAuth2": 4.75})
    with _build_client(reranker=stub) as client:
        response = client.post(
            _URL,
            headers={"X-API-Key": "ret-valid-key"},
            json={"query": "OAuth2 SSO module", "k": 3, "rerank": True},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["reranked"] is True
    assert body["rerank_time_ms"] >= 0
    assert body["results"][0]["rerank_score"] == pytest.approx(4.75)


def test_retrieval_search_supports_transform_override() -> None:
    """
    GIVEN a valid RETRIEVAL_API_KEY and a configured QueryTransformer
    WHEN POST /api/v1/retrieval/search is called with transform=True
    THEN HTTP 200 returns transform_technique_used, sub_queries, transform_time_ms, and fused results.
    """
    stub_transformer = AsyncMock(spec=QueryTransformer)
    stub_transformer.transform = AsyncMock(
        return_value=QueryTransformResult(
            technique="expansion",
            sub_queries=["enterprise OAuth2 SSO", "single sign-on identity portal"],
            transform_time_ms=9,
        )
    )
    with _build_client(query_transformer=stub_transformer) as client:
        app = client.app
        # Provide embed_many for multi-query embedding on the existing mocked embedder.
        embedder_override = app.dependency_overrides[get_embedder]()  # type: ignore[union-attr]
        embedder_override.embed_many = AsyncMock(
            return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS]
        )
        response = client.post(
            _URL,
            headers={"X-API-Key": "ret-valid-key"},
            json={"query": "Estimate enterprise OAuth2 SSO portal cost", "k": 3, "transform": True},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["transform_technique_used"] == "expansion"
    assert body["sub_queries"] == ["enterprise OAuth2 SSO", "single sign-on identity portal"]
    assert body["transform_time_ms"] == 9
    assert body["results"][0]["chunk_id"] == 11
