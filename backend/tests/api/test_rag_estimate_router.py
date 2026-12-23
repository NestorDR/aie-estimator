# tests/api/test_rag_estimate_router.py
"""FastAPI ASGI integration tests for ``POST /api/v1/estimate/from-transcript``."""

# --- Python Standard Library ---
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
from fastapi.testclient import TestClient
import httpx
from openai import APIConnectionError, RateLimitError
from pydantic import SecretStr
import pytest

# --- App modules ---
from aie_estimator.api.rag.rate_limiting import RateLimiter
from aie_estimator.dependencies import (
    get_idempotency_store,
    get_rag_estimator,
    get_rate_limiter,
    get_semantic_retriever,
    get_settings,
)
from aie_estimator.generation.rag.estimator import RagEstimator, RagGenerationError
from aie_estimator.generation.rag.idempotency import IdempotencyStore
from aie_estimator.generation.rag.query_reformulator import QueryReformulationError, QueryReformulator
from aie_estimator.generation.rag.retriever import RetrieverUnavailableError, SemanticRetriever
from aie_estimator.schemas.query_reformulation import EstimationQuery, ReformulationResult
from aie_estimator.schemas.rag_estimation import (
    Estimate,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)
from aie_estimator.schemas.search import SearchResponse, SearchResult
from aie_estimator.server import create_app
from aie_estimator.settings import Environment, Settings

_URL: Final[str] = "/api/v1/estimate/from-transcript"
_RETRIEVAL_URL: Final[str] = "/api/v1/retrieval/search"
_EMBEDDING_REQUEST: Final[httpx.Request] = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def _sample_estimate() -> Estimate:
    """
    Build a coherent grounded ``Estimate`` fixture for router integration tests.

    :return: Populated ``Estimate`` instance.
    """
    return Estimate(
        total_estimated_hours=60,
        duration_weeks=2,
        modules=[
            WorkModule(
                name="Authentication",
                tasks=[
                    TaskItem(
                        name="OAuth2 login",
                        estimated_hours=60,
                        grounded=True,
                        sources=[
                            SourceReference(
                                chunk_id=12,
                                document_id=1,
                                evidence="OAuth2 login effort: 60 hours.",
                            )
                        ],
                    )
                ],
            )
        ],
        sources=[SourceCitation(chunk_id=12, relevance="high", used_for="OAuth2 reference")],
        assumptions=[],
        confidence="medium",
        reasoning="Grounded in historical chunk 12.",
        insufficient_context_explanation=None,
    )


def _make_real_estimator(store: IdempotencyStore) -> tuple[RagEstimator, MagicMock, MagicMock]:
    """
    Build a ``RagEstimator`` with mocked reformulator and retriever plus an in-memory ``IdempotencyStore``.

    :param store: In-memory ``IdempotencyStore`` instance.

    :return: Tuple of ``(estimator, reformulator_mock, retriever_mock)``.
    """
    reformulator = MagicMock(spec=QueryReformulator)
    reformulator.reformulate = AsyncMock(
        return_value=ReformulationResult(
            query=EstimationQuery(function="Customer portal with OAuth2"),
            search_text="Customer portal with OAuth2",
            sub_queries=["OAuth2 authentication"],
            filters=None,
        )
    )
    retriever = MagicMock(spec=SemanticRetriever)
    retriever.search_by_queries = AsyncMock(
        return_value=SearchResponse(
            query="OAuth2 authentication",
            k=5,
            mode="vector",
            search_time_ms=12,
            low_confidence=False,
            results=[
                SearchResult(
                    chunk_id=12,
                    document_id=1,
                    chunk_type="budget_component",
        document_type="historical_budget",
                    content="OAuth2 login effort: 60 hours.",
                    distance=0.15,
                )
            ],
        )
    )
    estimator = RagEstimator(reformulator, retriever, idempotency_store=store)
    return estimator, reformulator, retriever


@contextmanager
def _build_client(
    *,
    estimator: Any = "default",
    retriever: SemanticRetriever | None = None,
    estimate_key: str | None = "est-valid-key",
    retrieval_key: str | None = "ret-valid-key",
    estimate_limit: int = 10,
    retrieval_limit: int = 120,
    limiter: RateLimiter | None = None,
    store: IdempotencyStore | None = None,
) -> Iterator[TestClient]:
    """
    Yield a ``TestClient`` wired for RAG estimation router integration testing.

    :param estimator: Custom estimator override, ``None`` to simulate unconfigured LLM, or ``"default"``.
    :param retriever: Optional ``SemanticRetriever`` override for cross-route tests.
    :param estimate_key: Configured ``ESTIMATE_API_KEY`` or ``None``.
    :param retrieval_key: Configured ``RETRIEVAL_API_KEY`` or ``None``.
    :param estimate_limit: Per-minute estimate rate limit.
    :param retrieval_limit: Per-minute retrieval rate limit.
    :param limiter: Optional shared ``RateLimiter`` instance.
    :param store: Optional ``IdempotencyStore`` instance.

    :return: Context manager yielding active ``TestClient``.
    """
    settings = Settings(
        app_env=Environment.TEST,
        estimate_api_key=SecretStr(estimate_key) if estimate_key is not None else None,
        retrieval_api_key=SecretStr(retrieval_key) if retrieval_key is not None else None,
        estimate_rate_limit_per_minute=estimate_limit,
        retrieval_rate_limit_per_minute=retrieval_limit,
    )
    active_limiter = limiter if limiter is not None else RateLimiter(redis_client=None, window_seconds=60)
    app = create_app(settings=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_rate_limiter] = lambda: active_limiter

    if estimator == "default":
        active_store = store if store is not None else IdempotencyStore(redis_client=None, ttl_seconds=60)
        resolved_estimator: Any = _make_real_estimator(active_store)[0]
        app.dependency_overrides[get_idempotency_store] = lambda: active_store
        app.dependency_overrides[get_rag_estimator] = lambda: resolved_estimator
    else:
        if store is not None:
            app.dependency_overrides[get_idempotency_store] = lambda: store
        app.dependency_overrides[get_rag_estimator] = lambda: estimator

    if retriever is not None:
        app.dependency_overrides[get_semantic_retriever] = lambda: retriever

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_estimate_from_transcript_succeeds_and_replays_idempotently() -> None:
    """
    GIVEN a valid ESTIMATE_API_KEY and an idempotency_key
    WHEN POST /api/v1/estimate/from-transcript is called twice with the same transcript and then with a different transcript
    THEN the first two calls return identical 200 Estimates with only one LLM call, and the third returns 409 Conflict.
    """
    store = IdempotencyStore(redis_client=None, ttl_seconds=60)
    estimator, reformulator, retriever = _make_real_estimator(store)
    expected = _sample_estimate()

    with (
        patch(
            "aie_estimator.generation.rag.estimator.call_llm",
            new_callable=AsyncMock,
            return_value={"result": expected, "model": "gpt-5-mini", "cost_usd": 0.001},
        ) as mock_call_llm,
        _build_client(estimator=estimator, store=store) as client,
    ):
        first = client.post(
            _URL,
            headers={"X-API-Key": "est-valid-key", "X-Request-ID": "req-est-1"},
            json={"transcript": "Need OAuth2 customer portal.", "idempotency_key": "idem-api-1"},
        )
        replay = client.post(
            _URL,
            headers={"X-API-Key": "est-valid-key", "X-Request-ID": "req-est-2"},
            json={"transcript": "Need OAuth2 customer portal.", "idempotency_key": "idem-api-1"},
        )
        conflict = client.post(
            _URL,
            headers={"X-API-Key": "est-valid-key", "X-Request-ID": "req-est-3"},
            json={"transcript": "Need mobile banking app instead.", "idempotency_key": "idem-api-1"},
        )
        # Original cached estimate must remain intact after a 409 conflict.
        replay_after_conflict = client.post(
            _URL,
            headers={"X-API-Key": "est-valid-key"},
            json={"transcript": "Need OAuth2 customer portal.", "idempotency_key": "idem-api-1"},
        )

    assert first.status_code == 200
    assert first.headers["X-Request-ID"] == "req-est-1"
    assert replay.status_code == 200
    assert replay.headers["X-Request-ID"] == "req-est-2"
    assert first.json() == replay.json()
    assert replay_after_conflict.status_code == 200
    assert replay_after_conflict.json() == first.json()
    assert conflict.status_code == 409
    assert "different transcript" in conflict.json()["detail"].lower()
    reformulator.reformulate.assert_awaited_once()
    retriever.search_by_queries.assert_awaited_once()
    mock_call_llm.assert_awaited_once()


@pytest.mark.parametrize(
    ("headers", "estimate_key"),
    [
        ({}, "est-valid-key"),
        ({"X-API-Key": "wrong-key"}, "est-valid-key"),
        ({"X-API-Key": "ascii-caller-key"}, "café-server-key"),
        ({"X-API-Key": "ret-valid-key"}, "est-valid-key"),
        ({"X-API-Key": "est-valid-key"}, None),
    ],
    ids=["missing_header", "wrong_key", "non_ascii_key", "cross_endpoint_retrieval_key", "unset_server_key"],
)
def test_estimate_from_transcript_fails_closed_with_401(
    headers: dict[str, str],
    estimate_key: str | None,
) -> None:
    """
    GIVEN missing, invalid, non-ASCII, cross-endpoint, or unset estimation API keys
    WHEN POST /api/v1/estimate/from-transcript is called
    THEN HTTP 401 with WWW-Authenticate: X-API-Key is returned without constructing an estimator.

    :param headers: Request headers dictionary.
    :param estimate_key: Configured server estimation API key or ``None``.
    """
    with _build_client(estimator=None, estimate_key=estimate_key) as client:
        response = client.post(_URL, headers=headers, json={"transcript": "Need OAuth2 portal."})

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "X-API-Key"


@pytest.mark.parametrize(
    "payload",
    [
        {"transcript": "   "},
        {"transcript": "Valid scope", "idempotency_key": ""},
        {"transcript": "Valid scope", "idempotency_key": "a" * 129},
        {"transcript": "Valid scope", "idempotency_key": "key with spaces"},
        {"transcript": "Valid scope", "idempotency_key": "key:colon"},
        {"transcript": "Valid scope", "idempotency_key": "key\nline"},
        {"transcript": "Valid scope", "extra_field": 1},
    ],
    ids=[
        "blank_transcript",
        "empty_idempotency_key",
        "oversized_idempotency_key",
        "space_idempotency_key",
        "colon_idempotency_key",
        "newline_idempotency_key",
        "extra_field",
    ],
)
def test_estimate_from_transcript_rejects_invalid_payload_with_422(payload: dict[str, Any]) -> None:
    """
    GIVEN an invalid request body
    WHEN POST /api/v1/estimate/from-transcript is called with valid credentials
    THEN HTTP 422 is returned without invoking the estimator.

    :param payload: Invalid JSON body.
    """
    mock_estimator = MagicMock(spec=RagEstimator)
    mock_estimator.estimate_from_transcript = AsyncMock()
    with _build_client(estimator=mock_estimator) as client:
        response = client.post(_URL, headers={"X-API-Key": "est-valid-key"}, json=payload)

    assert response.status_code == 422
    mock_estimator.estimate_from_transcript.assert_not_called()


def test_estimate_from_transcript_returns_503_when_estimator_unconfigured() -> None:
    """
    GIVEN get_rag_estimator returning None
    WHEN POST /api/v1/estimate/from-transcript is called with valid credentials
    THEN HTTP 503 with sanitized detail is returned.
    """
    with _build_client(estimator=None) as client:
        response = client.post(_URL, headers={"X-API-Key": "est-valid-key"}, json={"transcript": "Need OAuth2."})

    assert response.status_code == 503
    assert "not configured" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (RetrieverUnavailableError("Embedding service is not available."), 503),
        (
            RateLimitError("Embedding rate limit secret", response=httpx.Response(429, request=_EMBEDDING_REQUEST), body=None),
            503,
        ),
        (APIConnectionError(message="Embedding API secret", request=_EMBEDDING_REQUEST), 502),
        (QueryReformulationError("Secret prompt echo"), 502),
        (RagGenerationError("Secret generation echo"), 502),
        (ValueError("Transcript cannot be blank."), 422),
    ],
    ids=[
        "retriever_unavailable_503",
        "embedding_rate_limit_503",
        "embedding_api_error_502",
        "reformulation_502",
        "generation_502",
        "value_error_422",
    ],
)
def test_estimate_from_transcript_maps_pipeline_errors_and_preserves_request_id(
    exc: Exception,
    expected_status: int,
) -> None:
    """
    GIVEN a pipeline or embedding provider exception raised by RagEstimator.estimate_from_transcript
    WHEN POST /api/v1/estimate/from-transcript handles the failure
    THEN the mapped HTTP status is returned with sanitized detail and X-Request-ID header.

    :param exc: Simulated pipeline exception.
    :param expected_status: Expected HTTP response status code.
    """
    mock_estimator = MagicMock(spec=RagEstimator)
    mock_estimator.estimate_from_transcript = AsyncMock(side_effect=exc)

    with _build_client(estimator=mock_estimator) as client:
        response = client.post(
            _URL,
            headers={"X-API-Key": "est-valid-key", "X-Request-ID": "req-err-77"},
            json={"transcript": "Need OAuth2."},
        )

    assert response.status_code == expected_status
    assert response.headers["X-Request-ID"] == "req-err-77"
    assert "secret" not in response.json()["detail"].lower()


def test_estimate_rate_limit_isolates_retrieval_scope() -> None:
    """
    GIVEN estimate_rate_limit_per_minute=1 and a shared RateLimiter
    WHEN the estimate limit is exhausted
    THEN /api/v1/estimate/from-transcript returns 429 + Retry-After while /api/v1/retrieval/search stays unaffected.
    """
    limiter = RateLimiter(redis_client=None, window_seconds=60)
    mock_estimator = MagicMock(spec=RagEstimator)
    mock_estimator.estimate_from_transcript = AsyncMock(return_value=_sample_estimate())
    mock_retriever = MagicMock(spec=SemanticRetriever)
    mock_retriever.iterative_scan = "strict_order"
    mock_retriever.ef_search = 40
    mock_retriever.reranker_enabled = False
    mock_retriever.temporal_decay_enabled = False
    mock_retriever.search_by_queries = AsyncMock(
        return_value=SearchResponse(
            query="OAuth2",
            k=5,
            mode="vector",
            search_time_ms=5,
            low_confidence=True,
            results=[],
        )
    )

    with _build_client(
        estimator=mock_estimator,
        retriever=mock_retriever,
        estimate_limit=1,
        retrieval_limit=5,
        limiter=limiter,
    ) as client:
        ok_est = client.post(_URL, headers={"X-API-Key": "est-valid-key"}, json={"transcript": "Need OAuth2."})
        limited_est = client.post(_URL, headers={"X-API-Key": "est-valid-key"}, json={"transcript": "Need OAuth2."})
        ok_ret = client.post(_RETRIEVAL_URL, headers={"X-API-Key": "ret-valid-key"}, json={"query": "OAuth2"})

    assert ok_est.status_code == 200
    assert limited_est.status_code == 429
    assert int(limited_est.headers["Retry-After"]) >= 1
    assert ok_ret.status_code == 200
