# tests/api/test_embeddings_router.py
"""HTTP router tests for transactional ``POST /api/v1/embeddings/ingest``."""

# --- Python Standard Library ---
from collections.abc import Generator
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock
import uuid

# --- Third Party Libraries ---
from fastapi.testclient import TestClient
import httpx
from openai import APIConnectionError, RateLimitError
import psycopg
import pytest

# --- App modules ---
from aie_estimator.dependencies import (
    get_chunker_registry,
    get_embedder,
    get_vector_store_repository,
)
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.chunking.strategies.hierarchical import HierarchicalChunker
from aie_estimator.generation.rag.chunking.strategies.recursive import RecursiveChunker
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker
from aie_estimator.server import create_app
from aie_estimator.settings import Environment, Settings

_URL: Final[str] = "/api/v1/embeddings/ingest"
_REQUEST: Final[httpx.Request] = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
_SOURCE_PATH: Final[str] = "data/budgets/budget_2024_q1_fintech.json"
_PAYLOAD: Final[dict[str, Any]] = {
    "source_path": _SOURCE_PATH,
    "document_type": "historical_budget",
    "content": {
        "budget_id": "BUD-2024-001",
        "client_metadata": {"name": "Acme Corp", "sector": "finance", "country": "ES"},
        "project_summary": "Online banking portal",
        "main_technology": "Python",
        "year": 2024,
        "total_estimated_hours": 80,
        "components": [
            {
                "component_id": "AUTH-001",
                "name": "Authentication",
                "description": "OAuth 2.0 login",
                "tech_stack": ["FastAPI"],
                "estimated_hours": 40,
                "complexity": "medium",
                "dependencies": [],
            },
            {
                "component_id": "PAY-001",
                "name": "Payments",
                "description": "Card payments",
                "tech_stack": ["Stripe"],
                "estimated_hours": 40,
                "complexity": "high",
                "dependencies": ["AUTH-001"],
            },
        ],
    },
}


@pytest.fixture(autouse=True)
def clean_dependency_overrides(client: TestClient) -> Generator[None, None, None]:
    """
    Ensure client.app.dependency_overrides is cleaned before and after each test.

    :param client: Shared TestClient fixture.
    """
    client.app.dependency_overrides.clear()
    yield
    client.app.dependency_overrides.clear()


def _make_repo(*, existing_id: int | None = None, persisted_id: int = 42) -> MagicMock:
    """Build a mocked ``VectorStoreRepository`` for offline router tests."""
    repo = MagicMock(spec=VectorStoreRepository)
    repo.find_document_id = AsyncMock(return_value=existing_id)
    repo.persist_document_with_chunks = AsyncMock(return_value=persisted_id)
    return repo


def _override_ingest_deps(
    client: TestClient,
    *,
    embedder: object | None,
    repo: object | None = None,
    chunker_registry: dict[str, Any] | None = None,
) -> MagicMock:
    """
    Install chunker registry, embedder, and vector store repository overrides.

    :param client: Shared TestClient fixture.
    :param embedder: Embedder double, or ``None`` to simulate a missing API key.
    :param repo: Optional repository double; defaults to a fresh mocked repository.
    :param chunker_registry: Optional chunker registry mapping.

    :return: Installed repository double.
    """
    resolved_repo = repo if repo is not None else _make_repo()
    client.app.dependency_overrides[get_chunker_registry] = lambda: (
        chunker_registry
        if chunker_registry is not None
        else {
            "structural": JSONStructuralChunker(),
            "recursive": RecursiveChunker(),
            "hierarchical": HierarchicalChunker(),
        }
    )
    client.app.dependency_overrides[get_embedder] = lambda: embedder
    client.app.dependency_overrides[get_vector_store_repository] = lambda: resolved_repo
    return resolved_repo  # type: ignore[return-value]


def test_ingest_persists_document_and_returns_metrics(client: TestClient) -> None:
    """
    GIVEN a valid single-document request, mocked embedder, and mocked repository
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 200 returns document_id, chunks_created, embedding_dimension, and ingestion_time_ms.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS])
    repo = _override_ingest_deps(client, embedder=embedder)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == 42
    assert body["chunks_created"] == 2
    assert body["embedding_dimension"] == EMBEDDING_DIMENSIONS
    assert isinstance(body["ingestion_time_ms"], int)
    assert body["ingestion_time_ms"] >= 0
    assert "Acme" not in response.text
    repo.persist_document_with_chunks.assert_awaited_once()


def test_ingest_duplicate_source_path_returns_409_with_document_id(client: TestClient) -> None:
    """
    GIVEN a source_path that already exists in public.documents
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 409 returns top-level detail and document_id without calling the embedder.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock()
    repo = _make_repo(existing_id=42)
    _override_ingest_deps(client, embedder=embedder, repo=repo)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 409
    assert response.json() == {"detail": "Document already ingested", "document_id": 42}
    embedder.embed_many.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {**_PAYLOAD, "source_path": "   "},
        {**_PAYLOAD, "document_type": "transcript"},
        {**_PAYLOAD, "unexpected": 1},
        {**_PAYLOAD, "strategy": "unsupported"},
    ],
    ids=["blank_source_path", "unsupported_document_type", "unknown_field", "unsupported_strategy"],
)
def test_ingest_invalid_payload_returns_422(client: TestClient, payload: dict[str, Any]) -> None:
    """
    GIVEN a payload violating source_path, document_type, extra=forbid, or strategy bounds
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 422 is returned and neither repository nor embedder is called.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock()
    repo = _override_ingest_deps(client, embedder=embedder)

    response = client.post(_URL, json=payload)

    assert response.status_code == 422
    repo.find_document_id.assert_not_called()
    embedder.embed_many.assert_not_called()


def test_ingest_missing_db_pool_returns_503(client: TestClient) -> None:
    """
    GIVEN an uninitialized PostgreSQL connection pool (db_pool is None)
    WHEN POST /api/v1/embeddings/ingest is called
    THEN ConnectionError maps to HTTP 503.
    """
    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 503
    assert "Database service unavailable" in response.json()["detail"]


def test_ingest_missing_embedder_returns_503(client: TestClient) -> None:
    """
    GIVEN no embedder because OPENAI_API_KEY is unset
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 503 is returned with a generic message.
    """
    _override_ingest_deps(client, embedder=None)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 503
    assert response.json()["detail"] == "Embedding service is not available."


def test_ingest_unavailable_chunker_strategy_returns_503(client: TestClient) -> None:
    """
    GIVEN a chunker registry where contextual_retrieval is None
    WHEN POST /api/v1/embeddings/ingest is called with strategy='contextual_retrieval'
    THEN HTTP 503 is returned and embed_many is never called.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock()
    _override_ingest_deps(
        client,
        embedder=embedder,
        chunker_registry={
            "structural": JSONStructuralChunker(),
            "recursive": RecursiveChunker(),
            "hierarchical": HierarchicalChunker(),
            "semantic": None,
            "propositional": None,
            "contextual_retrieval": None,
        },
    )

    response = client.post(_URL, json={**_PAYLOAD, "strategy": "contextual_retrieval"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Requested chunking strategy is not available."
    embedder.embed_many.assert_not_called()


@pytest.mark.parametrize(
    ("service_error", "expected_status"),
    [
        (RateLimitError("rate limited", response=httpx.Response(429, request=_REQUEST), body=None), 503),
        (APIConnectionError(request=_REQUEST), 502),
        (psycopg.OperationalError("secret db detail"), 503),
        (RuntimeError("secret upstream detail"), 500),
    ],
    ids=["rate_limit_503", "api_error_502", "psycopg_error_503", "unexpected_500"],
)
def test_ingest_failure_maps_to_sanitized_status(
    client: TestClient,
    service_error: Exception,
    expected_status: int,
) -> None:
    """
    GIVEN an embedder or repository raising rate-limit, API, psycopg, or unexpected errors
    WHEN POST /api/v1/embeddings/ingest is called
    THEN the mapped HTTP status is returned with a generic detail hiding internal errors.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(side_effect=service_error)
    _override_ingest_deps(client, embedder=embedder)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == expected_status
    assert "secret" not in response.text


@pytest.mark.parametrize(
    ("strategy", "expected_chunk_types", "vectors"),
    [
        ("recursive", ["budget_segment"], [[0.1] * EMBEDDING_DIMENSIONS]),
        (
            "hierarchical",
            ["budget_parent", "budget_component", "budget_component"],
            [[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS, [0.3] * EMBEDDING_DIMENSIONS],
        ),
    ],
    ids=["recursive", "hierarchical"],
)
def test_ingest_dispatches_explicit_strategy_and_chunk_types(
    client: TestClient,
    strategy: str,
    expected_chunk_types: list[str],
    vectors: list[list[float]],
) -> None:
    """
    GIVEN a valid payload with an explicit chunking strategy
    WHEN POST /api/v1/embeddings/ingest is called
    THEN the registry resolves the requested strategy and persists derived chunk_types.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=vectors)
    repo = _override_ingest_deps(client, embedder=embedder)

    response = client.post(_URL, json={**_PAYLOAD, "strategy": strategy})

    assert response.status_code == 200
    assert response.json()["chunks_created"] == len(expected_chunk_types)
    persisted_chunks = repo.persist_document_with_chunks.await_args.kwargs["chunks"]
    assert [chunk.chunk_type for chunk in persisted_chunks] == expected_chunk_types


def test_ingest_unversioned_path_is_not_exposed(client: TestClient) -> None:
    """
    GIVEN the application routes
    WHEN POST /embeddings/ingest is called without the /api/v1 prefix
    THEN HTTP 404 is returned.
    """
    assert client.post("/embeddings/ingest", json=_PAYLOAD).status_code == 404


@pytest.mark.live_db
@pytest.mark.anyio
async def test_live_db_transactional_ingest_conflict_and_rollback() -> None:
    """
    GIVEN a live pgvector/pgvector:pg17 database with migrations applied
    WHEN POST /api/v1/embeddings/ingest runs for a new source_path, a duplicate source_path,
         and a failing embedder call
    THEN the first commits document + chunks atomically, the second returns 409 with document_id,
         and the failing embedder call leaves zero orphaned rows.
    """
    settings = Settings(app_env=Environment.DEV)
    if settings.get_database_kwargs() is None:
        pytest.skip("PostgreSQL credentials are not configured for live_db test.")

    pool = await open_pool(settings)
    source_ok = f"test/live-ingest-{uuid.uuid4()}.json"
    source_fail = f"test/live-ingest-fail-{uuid.uuid4()}.json"
    app = create_app(settings=settings)
    app.state.db_pool = pool

    embedder = MagicMock()
    embedder.embed_many = AsyncMock(
        return_value=[[0.1] * EMBEDDING_DIMENSIONS, [0.2] * EMBEDDING_DIMENSIONS]
    )
    app.dependency_overrides[get_chunker_registry] = lambda: {"structural": JSONStructuralChunker()}
    app.dependency_overrides[get_embedder] = lambda: embedder

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as async_client:
            ok_resp = await async_client.post(_URL, json={**_PAYLOAD, "source_path": source_ok})
            assert ok_resp.status_code == 200
            doc_id = ok_resp.json()["document_id"]
            assert ok_resp.json()["chunks_created"] == 2

            dup_resp = await async_client.post(_URL, json={**_PAYLOAD, "source_path": source_ok})
            assert dup_resp.status_code == 409
            assert dup_resp.json() == {"detail": "Document already ingested", "document_id": doc_id}

            embedder.embed_many = AsyncMock(side_effect=RuntimeError("simulated embedder outage"))
            fail_resp = await async_client.post(_URL, json={**_PAYLOAD, "source_path": source_fail})
            assert fail_resp.status_code == 500

        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT COUNT(*) FROM public.chunks WHERE document_id = %s;", (doc_id,))
            assert (await cur.fetchone())[0] == 2
            await cur.execute("SELECT COUNT(*) FROM public.documents WHERE source_path = %s;", (source_fail,))
            assert (await cur.fetchone())[0] == 0
    finally:
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM public.documents WHERE source_path = ANY(%s);",
                ([source_ok, source_fail],),
            )
        await close_pool(pool)
