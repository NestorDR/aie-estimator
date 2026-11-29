# tests/api/test_embeddings_router.py

# --- Python Standard Library ---
from collections.abc import Generator
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from fastapi.testclient import TestClient
import httpx
from openai import APIConnectionError, RateLimitError
import pytest

# --- App modules ---
from aie_estimator.dependencies import get_chunker_registry, get_embedder, get_settings
from aie_estimator.domain.schemas.embeddings import Chunk, ChunkingResult
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.generation.rag.chunking.strategies.hierarchical import HierarchicalChunker
from aie_estimator.generation.rag.chunking.strategies.recursive import RecursiveChunker
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker

_URL: Final[str] = "/api/v1/embeddings/ingest"
_REQUEST: Final[httpx.Request] = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
_PAYLOAD: Final[dict[str, Any]] = {
    "budgets": [
        {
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
        }
    ]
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


def _override_embedder(client: TestClient, embedder: object | None) -> None:
    """
    Install the chunker registry and the given embedder double as dependency overrides.

    :param client: Shared TestClient fixture.
    :param embedder: Embedder double, or ``None`` to simulate a missing API key.
    """
    client.app.dependency_overrides[get_chunker_registry] = lambda: {
        "structural": JSONStructuralChunker(),
        "recursive": RecursiveChunker(),
        "hierarchical": HierarchicalChunker(),
    }
    client.app.dependency_overrides[get_embedder] = lambda: embedder


def test_ingest_returns_embedded_chunks_and_stats(client: TestClient) -> None:
    """
    GIVEN a valid budget with two components and a mocked embedder
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 200 returns one embedded chunk per component in order and cost computed from token totals.

    :param client: Shared TestClient fixture.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])
    _override_embedder(client, embedder)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert [chunk["chunk_id"] for chunk in body["chunks"]] == ["BUD-2024-001::AUTH-001", "BUD-2024-001::PAY-001"]
    assert [chunk["embedding"] for chunk in body["chunks"]] == [[0.1, 0.2], [0.3, 0.4]]
    assert "Acme" not in response.text
    stats = body["stats"]
    assert (stats["total_budgets"], stats["total_chunks"]) == (1, 2)
    assert stats["total_tokens"] == sum(chunk["token_count"] for chunk in body["chunks"])
    assert stats["estimated_cost_usd"] == estimate_cost(get_settings().embedding_model, stats["total_tokens"], 0)


def test_ingest_unpriced_model_reports_zero_cost(client: TestClient) -> None:
    """
    GIVEN an embedding model absent from the pricing catalog
    WHEN POST /api/v1/embeddings/ingest is called
    THEN estimated_cost_usd is 0.0.

    :param client: Shared TestClient fixture.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=[[0.1], [0.2]])
    _override_embedder(client, embedder)
    settings = MagicMock(embedding_model="unpriced-embedding-model")
    client.app.dependency_overrides[get_settings] = lambda: settings

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["stats"]["estimated_cost_usd"] == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        {"budgets": []},
        {"budgets": _PAYLOAD["budgets"], "unexpected": 1},
        {"budgets": _PAYLOAD["budgets"], "strategy": "unsupported"},
    ],
    ids=["empty_budgets", "unknown_field", "unsupported_strategy"],
)
def test_ingest_invalid_payload_returns_422(client: TestClient, payload: dict[str, Any]) -> None:
    """
    GIVEN a payload with an empty budget list or an unknown field
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 422 is returned and the embedder is never called.

    :param client: Shared TestClient fixture.
    :param payload: Invalid request body.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock()
    _override_embedder(client, embedder)

    response = client.post(_URL, json=payload)

    assert response.status_code == 422
    embedder.embed_many.assert_not_called()


@pytest.mark.parametrize(
    ("embedder_error", "expected_status"),
    [
        (RateLimitError("rate limited", response=httpx.Response(429, request=_REQUEST), body=None), 503),
        (APIConnectionError(request=_REQUEST), 502),
        (RuntimeError("secret upstream detail"), 500),
    ],
    ids=["rate_limit_503", "api_error_502", "unexpected_500"],
)
def test_ingest_embedder_failure_maps_to_sanitized_status(
    client: TestClient,
    embedder_error: Exception,
    expected_status: int,
) -> None:
    """
    GIVEN an embedder raising a rate-limit, API, or unexpected error
    WHEN POST /api/v1/embeddings/ingest is called
    THEN the mapped HTTP status is returned with a generic detail that hides the upstream message.

    :param client: Shared TestClient fixture.
    :param embedder_error: Exception raised by the mocked embedder.
    :param expected_status: Expected HTTP status code.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(side_effect=embedder_error)
    _override_embedder(client, embedder)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == expected_status
    assert "secret upstream detail" not in response.text


def test_ingest_missing_embedder_returns_503(client: TestClient) -> None:
    """
    GIVEN no embedder because OPENAI_API_KEY is unset
    WHEN POST /api/v1/embeddings/ingest is called
    THEN HTTP 503 is returned with a generic message.

    :param client: Shared TestClient fixture.
    """
    _override_embedder(client, None)

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 503
    assert response.json()["detail"] == "Embedding service is not available."


@pytest.mark.parametrize(
    ("strategy", "expected_ids", "vectors"),
    [
        ("recursive", ["BUD-2024-001::r0"], [[0.1, 0.2]]),
        (
            "hierarchical",
            ["BUD-2024-001::parent", "BUD-2024-001::AUTH-001", "BUD-2024-001::PAY-001"],
            [[0.1], [0.2], [0.3]],
        ),
    ],
    ids=["recursive", "hierarchical"],
)
def test_ingest_dispatches_explicit_strategy_and_rolls_extra_cost(
    client: TestClient,
    strategy: str,
    expected_ids: list[str],
    vectors: list[list[float]],
) -> None:
    """
    GIVEN a valid payload with an explicit chunking strategy
    WHEN POST /api/v1/embeddings/ingest is called
    THEN the registry resolves the requested strategy and embeds its chunks.

    :param client: Shared TestClient fixture.
    :param strategy: Strategy name submitted in the request body.
    :param expected_ids: Deterministic chunk identifiers expected in the response.
    :param vectors: Mocked embedding vectors matching the expected chunk count.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=vectors)
    _override_embedder(client, embedder)

    response = client.post(_URL, json={**_PAYLOAD, "strategy": strategy})

    assert response.status_code == 200
    assert [chunk["chunk_id"] for chunk in response.json()["chunks"]] == expected_ids


def test_ingest_adds_chunking_extra_cost_to_estimated_cost(client: TestClient) -> None:
    """
    GIVEN a chunker returning non-zero extra_cost_usd on an unpriced embedding model
    WHEN POST /api/v1/embeddings/ingest is called
    THEN estimated_cost_usd includes ChunkingResult.extra_cost_usd.

    :param client: Shared TestClient fixture.
    """
    class _CostlyStubChunker:
        strategy_name = "structural"

        async def chunk(self, budgets: list[Any]) -> ChunkingResult:
            return ChunkingResult(
                chunks=[Chunk(chunk_id="BUD-2024-001::AUTH-001", text="stub", metadata={}, token_count=1)],
                extra_api_calls=1,
                extra_cost_usd=0.05,
                latency_ms=1.0,
            )

    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=[[0.9, 0.8]])
    client.app.dependency_overrides[get_chunker_registry] = lambda: {"structural": _CostlyStubChunker()}
    client.app.dependency_overrides[get_embedder] = lambda: embedder
    client.app.dependency_overrides[get_settings] = lambda: MagicMock(embedding_model="unpriced-model")

    response = client.post(_URL, json=_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["stats"]["estimated_cost_usd"] == pytest.approx(0.05)


def test_ingest_unversioned_path_is_not_exposed(client: TestClient) -> None:
    """
    GIVEN the application routes
    WHEN POST /embeddings/ingest is called without the /api/v1 prefix
    THEN HTTP 404 is returned.

    :param client: Shared TestClient fixture.
    """
    assert client.post("/embeddings/ingest", json=_PAYLOAD).status_code == 404


def test_ingest_unavailable_chunker_strategy_returns_503(client: TestClient) -> None:
    """
    GIVEN a chunker registry where contextual_retrieval is None (missing ANTHROPIC_API_KEY)
    WHEN POST /api/v1/embeddings/ingest is called with strategy='contextual_retrieval'
    THEN HTTP 503 is returned and embed_many is never called.

    :param client: Shared TestClient fixture.
    """
    embedder = MagicMock()
    embedder.embed_many = AsyncMock()
    client.app.dependency_overrides[get_embedder] = lambda: embedder
    client.app.dependency_overrides[get_chunker_registry] = lambda: {
        "structural": JSONStructuralChunker(),
        "recursive": RecursiveChunker(),
        "hierarchical": HierarchicalChunker(),
        "semantic": None,
        "propositional": None,
        "contextual_retrieval": None,
    }

    response = client.post(_URL, json={**_PAYLOAD, "strategy": "contextual_retrieval"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Requested chunking strategy is not available."
    embedder.embed_many.assert_not_called()
