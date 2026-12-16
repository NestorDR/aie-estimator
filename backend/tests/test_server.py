# tests/test_server.py

# --- Python Standard Library ---
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

# --- Third Party Libraries ---
from fastapi import FastAPI
from fastapi.testclient import TestClient
import psycopg
from pydantic import SecretStr
import pytest
import structlog

# --- App modules ---
from aie_estimator.foundation.attachments.extractor import AttachmentExtractionError
from aie_estimator.model_catalog import get_supported_models
from aie_estimator.server import Server, create_app
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.settings import Settings


def test_server_read_root_endpoint(client: TestClient) -> None:
    """
    GIVEN a running application server
    WHEN a GET request is sent to /
    THEN HTTP 200 is returned with welcome metadata.

    :param client: Shared TestClient fixture.
    """
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "OK"
    assert "Welcome to the Estimator Services" in data["message"]


def test_server_llm_provider_error_handler(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a failing LLM provider invocation
    WHEN a client sends a POST request to /api/v1/estimate
    THEN HTTP 500 is returned with a consistent, sanitized error message.

    :param client: TestClient fixture.
    :param monkeypatch: Pytest monkeypatch fixture.
    """

    async def mock_failing_generation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise LLMProviderError("Upstream provider connection refused.")

    monkeypatch.setattr(
        "aie_estimator.domain.estimations_service.EstimationService.generate_estimation",
        mock_failing_generation,
    )

    response = client.post(
        "/api/v1/estimate",
        json={
            "description": "This description is long enough to satisfy schema validation constraints for testing.",
            "project_type": "web_saas",
            "detail_level": "medium",
            "output_format": "phases_table",
        },
    )

    assert response.status_code == 500
    data = response.json()
    assert "detail" in data
    assert "error occurred while generating the estimation" in data["detail"].lower()


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_detail"),
    [
        (RuntimeError("Fatal memory segmentation or hardware error."), 500, "Unexpected server error"),
        (ConnectionError("Connection pool refused."), 503, "Database service unavailable"),
        (psycopg.OperationalError("PostgreSQL connection lost."), 503, "Database service unavailable"),
    ],
    ids=["unhandled_runtime_error", "connection_error", "psycopg_error"],
)
def test_server_unhandled_exception_handler(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: int,
    expected_detail: str,
) -> None:
    """
    GIVEN an unexpected runtime error or ConnectionError raised during request handling
    WHEN a client sends a request to an endpoint
    THEN a sanitized HTTP 500 or 503 response is returned.

    :param app: FastAPI application fixture.
    :param monkeypatch: Pytest monkeypatch fixture.
    :param error: Exception raised by the service layer.
    :param expected_status: Expected HTTP status code.
    :param expected_detail: Substring expected in the response detail.
    """

    async def mock_failing_generation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise error

    monkeypatch.setattr(
        "aie_estimator.domain.estimations_service.EstimationService.generate_estimation",
        mock_failing_generation,
    )

    with TestClient(app, raise_server_exceptions=False) as no_raise_client:
        response = no_raise_client.post(
            "/api/v1/estimate",
            json={
                "description": "Valid length project description for runtime exception testing.",
                "project_type": "web_saas",
                "detail_level": "medium",
                "output_format": "phases_table",
            },
        )

    assert response.status_code == expected_status
    assert expected_detail in response.json()["detail"]


def test_server_openapi_includes_supported_models_enum() -> None:
    """
    GIVEN a configured Server instance with customized OpenAPI generation
    WHEN create_app().openapi() is called
    THEN the EstimationRequest model schema contains an enum containing all supported models and None.
    """
    openapi_doc = create_app().openapi()
    model_prop = openapi_doc["components"]["schemas"]["EstimationRequest"]["properties"]["model"]
    assert "enum" in model_prop
    enum_values = model_prop["enum"]
    assert None in enum_values
    for model in get_supported_models():
        assert model in enum_values


def test_create_app_factory_returns_configured_app() -> None:
    """
    GIVEN the create_app factory
    WHEN invoked without parameters
    THEN a valid, configured FastAPI application is returned.
    """
    new_app = create_app()
    assert isinstance(new_app, FastAPI)
    assert new_app.title == "API - Estimator"
    paths = new_app.openapi()["paths"]
    assert "/api/v1/estimate" in paths
    assert "/api/v1/sessions" in paths
    assert "/api/v1/sessions/{session_id}" in paths


def test_create_app_factory_with_custom_settings() -> None:
    """
    GIVEN custom application settings
    WHEN create_app is invoked with the custom settings
    THEN the created application reflects the provided settings.
    """
    custom_settings = Settings(openai_api_key="custom-key", server_port=9999)
    custom_app = create_app(custom_settings)
    assert isinstance(custom_app, FastAPI)


def test_server_init_with_custom_settings() -> None:
    """
    GIVEN custom application settings
    WHEN Server is instantiated with those settings
    THEN server.settings stores the custom instance directly.
    """
    custom_settings = Settings(openai_api_key="custom-key", server_port=8888)
    custom_server = Server(settings=custom_settings)
    assert custom_server.settings is custom_settings
    assert custom_server.settings.server_port == 8888


def test_server_session_not_found_exception_handler(client: TestClient) -> None:
    """
    GIVEN a request targeting a missing conversational session
    WHEN SessionNotFoundError propagates out of the router
    THEN Server returns HTTP 404 with {"detail": "Session not found"}.

    :param client: Shared TestClient fixture.
    """
    response = client.get("/api/v1/sessions/missing-id")
    assert response.status_code == 404
    assert response.json() == {"detail": "Session not found"}


def test_server_attachment_exception_handler(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN an AttachmentExtractionError raised during request handling
    WHEN the exception reaches Server's centralized handler
    THEN HTTP 422 is returned with structured reason, filename, and message details.

    :param client: Shared TestClient fixture.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    error = AttachmentExtractionError("broken.pdf", "Failed to extract text from broken.pdf")
    expected_status = 422
    expected_reason = "attachment_extraction_failed"
    expected_filename = "broken.pdf"

    async def mock_failing_generation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise error

    monkeypatch.setattr(
        "aie_estimator.domain.estimations_service.EstimationService.generate_estimation",
        mock_failing_generation,
    )

    response = client.post(
        "/api/v1/estimate",
        json={
            "description": "Valid length project description for attachment exception handler verification.",
            "project_type": "web_saas",
            "detail_level": "medium",
            "output_format": "phases_table",
        },
    )

    assert response.status_code == expected_status
    detail = response.json()["detail"]
    assert detail["reason"] == expected_reason
    assert detail["filename"] == expected_filename
    assert error.message in detail["message"]


def test_server_lifespan_skips_database_when_unconfigured(app: FastAPI) -> None:
    """
    GIVEN default test settings with postgres_password set to None
    WHEN TestClient enters and exits the lifespan context
    THEN app.state.db_pool remains None without attempting PostgreSQL connections.

    :param app: Configured FastAPI test application fixture.
    """
    with TestClient(app) as test_client:
        assert test_client.app.state.db_pool is None  # type: ignore[union-attr]


def test_server_lifespan_opens_recovers_stale_jobs_and_closes_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN Settings with postgres_password configured
    WHEN Server lifespan starts and shuts down
    THEN open_pool runs, fail_stale_jobs recovers orphaned rows, and close_pool cleans up on exit.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(
        "aie_estimator.generation.cag.semantic.EstimationSemanticCache.initialize_index",
        AsyncMock(return_value=None),
    )
    mock_pool = MagicMock()
    mock_open = AsyncMock(return_value=mock_pool)
    mock_close = AsyncMock(return_value=None)
    mock_fail_stale = AsyncMock(return_value=1)

    settings = Settings(openai_api_key="test-key", postgres_password=SecretStr("pass"))
    test_app = create_app(settings)

    with (
        patch("aie_estimator.server.open_pool", mock_open),
        patch("aie_estimator.server.close_pool", mock_close),
        patch("aie_estimator.server.JobsRepository.fail_stale_jobs", mock_fail_stale),
        TestClient(test_app) as test_client,
    ):
        assert test_client.app.state.db_pool is mock_pool  # type: ignore[union-attr]

    mock_open.assert_awaited_once_with(settings)
    mock_fail_stale.assert_awaited_once()
    mock_close.assert_awaited_once_with(mock_pool)
    assert test_app.state.db_pool is None


def test_server_lifespan_raises_runtime_error_when_open_pool_fails() -> None:
    """
    GIVEN Settings with postgres_password configured when open_pool raises ConnectionError
    WHEN TestClient starts the application lifespan
    THEN RuntimeError is raised during startup.
    """
    settings = Settings(openai_api_key="test-key", postgres_password=SecretStr("pass"))
    test_app = create_app(settings)

    with (
        patch("aie_estimator.server.open_pool", AsyncMock(side_effect=ConnectionError("Pool refused"))),
        patch("aie_estimator.server.close_pool", AsyncMock(return_value=None)),
        pytest.raises(RuntimeError, match=r"database connection pool"),
        TestClient(test_app),
    ):
        pass


def test_request_id_middleware_preserves_mints_and_unbinds_contextvars(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    GIVEN requests with and without an X-Request-ID header
    WHEN handled by the FastAPI server
    THEN X-Request-ID is echoed or minted as UUIDv4, bound into logs, and unbound on exit.

    :param client: Shared TestClient fixture.
    :param caplog: Pytest log capture fixture.
    """
    structlog.contextvars.unbind_contextvars("request_id")
    with caplog.at_level(logging.INFO):
        explicit = client.get("/api/v1/sessions/missing-id", headers={"X-Request-ID": "req-custom-123"})
        minted = client.get("/")

    assert explicit.status_code == 404
    assert explicit.headers["X-Request-ID"] == "req-custom-123"
    assert "req-custom-123" in caplog.text
    assert minted.status_code == 200
    minted_uuid = UUID(minted.headers["X-Request-ID"])
    assert minted_uuid.version == 4
    assert structlog.contextvars.get_contextvars().get("request_id") is None


def test_cors_exposes_request_id_and_retry_after_headers(client: TestClient) -> None:
    """
    GIVEN a cross-origin request from an allowed localhost origin
    WHEN the server returns a response
    THEN Access-Control-Expose-Headers exposes X-Request-ID and Retry-After.

    :param client: Shared TestClient fixture.
    """
    response = client.get("/", headers={"Origin": "http://localhost"})
    exposed = response.headers.get("access-control-expose-headers", "")
    assert "X-Request-ID" in exposed
    assert "Retry-After" in exposed


def test_openapi_registers_api_key_scheme_only_on_isolated_rag_routes() -> None:
    """
    GIVEN the generated OpenAPI specification
    WHEN inspecting securitySchemes and route operations
    THEN X-API-Key is declared for /api/v1/retrieval/search and /api/v1/estimate/from-transcript only.
    """
    openapi_doc = create_app().openapi()
    schemes = openapi_doc.get("components", {}).get("securitySchemes", {})
    assert "APIKeyHeader" in schemes
    assert schemes["APIKeyHeader"]["name"] == "X-API-Key"
    assert schemes["APIKeyHeader"]["in"] == "header"

    paths = openapi_doc["paths"]
    assert "security" in paths["/api/v1/retrieval/search"]["post"]
    assert "security" in paths["/api/v1/estimate/from-transcript"]["post"]
    assert "security" not in paths["/api/v1/search"]["post"]
    assert "security" not in paths["/api/v1/estimate"]["post"]


def test_server_lifespan_closes_initialized_rag_app_state_singletons() -> None:
    """
    GIVEN a FastAPI app whose app.state holds initialized rate_limiter and idempotency_store
    WHEN TestClient exits the lifespan context
    THEN both close() coroutines are awaited and app.state attributes reset to None.
    """
    mock_limiter = MagicMock()
    mock_limiter.close = AsyncMock(return_value=None)
    mock_store = MagicMock()
    mock_store.close = AsyncMock(return_value=None)
    test_app = create_app(settings=Settings())

    with TestClient(test_app):
        test_app.state.rate_limiter = mock_limiter
        test_app.state.idempotency_store = mock_store
        assert test_app.state.reranker is None
        test_app.state.reranker = MagicMock()

    mock_limiter.close.assert_awaited_once()
    mock_store.close.assert_awaited_once()
    assert test_app.state.rate_limiter is None
    assert test_app.state.idempotency_store is None
    assert test_app.state.reranker is None


def test_server_500_unhandled_exception_echoes_request_id(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN an unhandled RuntimeError triggering general_exception_handler
    WHEN a client sends a request with X-Request-ID
    THEN the HTTP 500 JSONResponse echoes X-Request-ID and unbinds contextvars.

    :param app: FastAPI application fixture.
    :param monkeypatch: Pytest monkeypatch fixture.
    """

    async def mock_failing_generation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Simulate an unexpected runtime failure inside estimation generation."""
        raise RuntimeError("Unexpected crash")

    monkeypatch.setattr(
        "aie_estimator.domain.estimations_service.EstimationService.generate_estimation",
        mock_failing_generation,
    )

    with TestClient(app, raise_server_exceptions=False) as no_raise_client:
        response = no_raise_client.post(
            "/api/v1/estimate",
            headers={"X-Request-ID": "req-500-trace"},
            json={
                "description": "Valid length project description for 500 header verification.",
                "project_type": "web_saas",
                "detail_level": "medium",
                "output_format": "phases_table",
            },
        )

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "req-500-trace"
    assert structlog.contextvars.get_contextvars().get("request_id") is None

