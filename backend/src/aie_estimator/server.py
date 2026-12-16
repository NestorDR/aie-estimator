# src/aie_estimator/server.py

# --- Python Standard Library ---
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Final
from uuid import uuid4

# --- Third Party Libraries ---
from fastapi import FastAPI, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
import psycopg
import structlog

# --- App modules ---
from aie_estimator.foundation.attachments.extractor import AttachmentExtractionError
from aie_estimator.foundation.guardrails.input import InputGuardrailViolation
from aie_estimator.ingestion.orchestrator import IngestionRejected
from aie_estimator.logging import configure_logging
from aie_estimator.model_catalog import get_supported_models
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.repositories.jobs import JobsRepository
from aie_estimator.api import (
    embeddings_router,
    estimations_router,
    health_router,
    ingestion_router,
    rag_estimate_router,
    retrieval_router,
    search_router,
    sessions_router,
)
from aie_estimator.api.rag.rate_limiting import RateLimitExceededError, rate_limit_exceeded_handler
from aie_estimator.generation.cag import get_exact_cache, get_semantic_cache
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.generation.conversation.store import SessionNotFoundError
from aie_estimator.settings import Settings, get_settings
from aie_estimator.telemetry import instrument_fastapi_app, setup_telemetry


class Server:
    """FastAPI server configuration and setup."""

    def __init__(self, settings: Settings | None = None) -> None:
        """
        Initialize server settings, structured logger, and the FastAPI application.

        :param settings: Optional Settings instance; defaults to singleton from get_settings().
        """
        self.settings: Settings = settings if settings is not None else get_settings()
        # Configure logging early to ensure workers spawned directly via ASGI imports have formatted logging
        configure_logging(self.settings)
        self.log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)
        self.app: FastAPI = self._setup_fastapi()

    def _setup_fastapi(self) -> FastAPI:
        """
        Set up the FastAPI application with all configurations.

        :return: Configured FastAPI application instance.
        """
        app = FastAPI(
            title="API - Estimator",
            description="REST API for the Estimator Services (Master AI Engineering).",
            version="0.1.0",
            lifespan=self.lifespan,
        )

        # Starlette wraps middlewares in reverse registration order (LIFO: Last-In, First-Out):
        # registering request_id_middleware after CORS (Cross-Origin Resource Sharing) makes it
        # outermost so every response, including CORS preflight replies and error responses, gets X-Request-ID.
        self._register_routers(app)
        self._register_exception_handlers(app)
        self._register_cors_middleware(app)
        self._register_request_id_middleware(app)
        self._setup_openapi(app)
        instrument_fastapi_app(app, self.settings)

        return app

    def _setup_openapi(self, app: FastAPI) -> None:
        """
        Configure custom OpenAPI schema generation to inject dynamic model catalog enums.

        :param app: FastAPI application instance to attach custom OpenAPI Generator to.
        """

        def custom_openapi() -> dict[str, Any] | None:
            if app.openapi_schema:
                return app.openapi_schema

            openapi_schema = get_openapi(
                title=app.title,
                version=app.version,
                openapi_version=app.openapi_version,
                description=app.description,
                routes=app.routes,
            )

            model_property = (
                openapi_schema.get("components", {}).get("schemas", {}).get("EstimationRequest", {}).get("properties", {}).get("model")
            )
            if model_property:
                model_property["enum"] = [*get_supported_models(), None]

            app.openapi_schema = openapi_schema
            return app.openapi_schema

        app.openapi = custom_openapi

    @staticmethod
    async def _close_state_client(app: FastAPI, attr_name: str, config_attr_name: str) -> None:
        """
        Close an optional app-state resource when initialized and clear its state slots.

        :param app: FastAPI application instance holding ``app.state``.
        :param attr_name: State attribute name storing the resource instance.
        :param config_attr_name: State attribute name storing the cached configuration key.
        """
        resource = getattr(app.state, attr_name, None)
        if resource is not None:
            await resource.close()
        setattr(app.state, attr_name, None)
        setattr(app.state, config_attr_name, None)

    @staticmethod
    def _reset_rag_app_state(app: FastAPI) -> None:
        """
        Reset lazily initialized RAG app-state singleton slots to ``None``.

        :param app: FastAPI application instance holding ``app.state``.
        """
        app.state.rate_limiter = None
        app.state.rate_limiter_config = None
        app.state.idempotency_store = None
        app.state.idempotency_store_config = None
        app.state.reranker = None

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        """
        Handle app startup and shutdown events.

        :param app: FastAPI application instance.
        :return: Asynchronous context manager managing application lifespan.
        """
        app.state.db_pool = None
        self._reset_rag_app_state(app)
        tracer_provider = None
        try:
            # Initialize OpenTelemetry TracerProvider
            tracer_provider = setup_telemetry(self.settings)

            self.log.info("api_startup_initiated", app_version=self.settings.app_version)

            if self.settings.get_database_kwargs() is not None:
                db_pool = await open_pool(self.settings)
                app.state.db_pool = db_pool
                await JobsRepository(db_pool).fail_stale_jobs()
            else:
                self.log.info("database_pool_skipped")

            app.state.settings = self.settings

            # Idempotently initialize the RediSearch semantic vector index on application startup.
            if self.settings.enable_semantic_cache:
                semantic_cache = get_semantic_cache()
                await semantic_cache.initialize_index()

            yield  # Application runs here

        except ConnectionError as e:
            raise RuntimeError("Application startup failed to establish database connection pool.") from e

        except Exception as e:
            self.log.critical("application_startup_failed", error=repr(e), exc_info=e)
            raise RuntimeError(f"Application startup failed due to an unexpected error: {e!r}.") from e

        finally:
            # Shutdown sequence
            self.log.info("application_shutdown_initiated")
            await close_pool(app.state.db_pool)
            app.state.db_pool = None
            if self.settings.enable_exact_cache:
                exact_cache = get_exact_cache()
                if exact_cache:
                    await exact_cache.close()
                    self.log.info("cache_closed cache=exact")
            if self.settings.enable_semantic_cache:
                semantic_cache = get_semantic_cache()
                if semantic_cache:
                    await semantic_cache.close()
                    self.log.info("cache_closed cache=semantic")
            await self._close_state_client(app, "rate_limiter", "rate_limiter_config")
            await self._close_state_client(app, "idempotency_store", "idempotency_store_config")
            self._reset_rag_app_state(app)
            if tracer_provider is not None:
                tracer_provider.shutdown()
            self.log.info("api_shutdown_completed")

    def _register_routers(self, app: FastAPI) -> None:
        """
        Register and configure application routes and health checks.

        :param app: FastAPI application instance to register routers on.
        """
        app.include_router(health_router.router)
        app.include_router(estimations_router.router)
        app.include_router(sessions_router.router)
        app.include_router(ingestion_router.router)
        app.include_router(embeddings_router.router)
        app.include_router(search_router.router)
        app.include_router(retrieval_router.router)
        app.include_router(rag_estimate_router.router)

        # Root endpoint
        @app.get("/", tags=["Root"])
        async def read_root() -> dict[str, str]:
            """
            Provides a simple status check endpoint.

            :return: Dictionary containing service status and welcome metadata.
            """
            return {
                "status": "OK",
                "message": f"Welcome to the Estimator Services version {self.settings.app_version}!",
            }

    def _register_exception_handlers(self, app: FastAPI) -> None:
        """
        Register exception handlers for the FastAPI application.

        :param app: FastAPI application instance to register exception handlers on.
        """

        app.add_exception_handler(RateLimitExceededError, rate_limit_exceeded_handler)  # type: ignore[arg-type]

        @app.exception_handler(InputGuardrailViolation)
        async def input_guardrail_exception_handler(request: Request, e: InputGuardrailViolation) -> JSONResponse:
            """
            Handle input guardrail rejections and return structured HTTP 400 responses.

            :param request: Incoming HTTP request blocked by guardrails.
            :param e: InputGuardrailViolation instance.

            :return: JSONResponse containing rejection reason and message.
            """
            self.log.info(
                "estimation_blocked_by_input_guardrail",
                reason=e.reason,
                message=e.message,
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": {"reason": e.reason, "message": e.message}},
            )

        @app.exception_handler(IngestionRejected)
        async def ingestion_rejected_exception_handler(request: Request, e: IngestionRejected) -> JSONResponse:
            """
            Handle rejected offline ingestion requests with structured HTTP 400 responses.

            :param request: Incoming HTTP request targeting a non-included catalog source.
            :param e: IngestionRejected instance.

            :return: JSONResponse containing rejection reason and message.
            """
            self.log.info(
                "ingestion_run_rejected",
                reason=e.reason,
                message=e.message,
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": {"reason": e.reason, "message": e.message}},
            )

        @app.exception_handler(SessionNotFoundError)
        async def session_not_found_exception_handler(request: Request, e: SessionNotFoundError) -> JSONResponse:
            """
            Handle missing or expired conversational session lookups with HTTP 404 responses.

            :param request: Incoming HTTP request targeting an unknown or expired session.
            :param e: SessionNotFoundError instance.

            :return: JSONResponse with HTTP 404 status code.
            """
            self.log.info("session_not_found", session_id=e.session_id)
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"detail": "Session not found"},
            )

        @app.exception_handler(AttachmentExtractionError)
        async def attachment_extraction_exception_handler(
            request: Request,
            e: AttachmentExtractionError,
        ) -> JSONResponse:
            """
            Handle attachment extraction, size, or count errors with HTTP 422 responses.

            :param request: Incoming HTTP request containing a failed or oversized attachment.
            :param e: AttachmentExtractionError instance.

            :return: JSONResponse with HTTP 422 status code and structured detail.
            """
            self.log.info("attachment_extraction_failed", filename=e.filename, message=e.message)
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={
                    "detail": {
                        "reason": "attachment_extraction_failed",
                        "filename": e.filename,
                        "message": e.message,
                    }
                },
            )

        @app.exception_handler(RequestValidationError)
        async def validation_exception_handler(request: Request, e: RequestValidationError) -> JSONResponse:
            """
            Handle request validation errors and return structured HTTP 422 responses.

            :param request: Incoming HTTP request that caused the validation error.
            :param e: Raised request validation error instance.

            :return: JSONResponse containing serialized validation error details.
            """
            self.log.warning("request_validation_failed", errors=e.errors())
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content=jsonable_encoder({"detail": "Validation Error", "errors": e.errors()}),
            )

        @app.exception_handler(ConnectionError)
        async def db_connection_exception_handler(request: Request, e: ConnectionError) -> JSONResponse:
            """
            Handle database connection failures and return structured HTTP 503 responses.

            :param request: Incoming HTTP request during which the error occurred.
            :param e: Database connection error instance.

            :return: JSONResponse indicating database service unavailability.
            """
            self.log.exception("database_connection_failed", error=repr(e), exc_info=e)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": f"Database service unavailable: {e!r}"},
            )

        @app.exception_handler(psycopg.Error)
        async def psycopg_exception_handler(request: Request, e: psycopg.Error) -> JSONResponse:
            """
            Handle unhandled PostgreSQL driver errors and return structured HTTP 503 responses.

            :param request: Incoming HTTP request during which the database error occurred.
            :param e: Raised psycopg.Error instance.

            :return: JSONResponse indicating database service unavailability.
            """
            self.log.exception("database_error_unhandled", error=repr(e), sqlstate=e.sqlstate, exc_info=e)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "Database service unavailable"},
            )

        @app.exception_handler(LLMProviderError)
        async def llm_provider_exception_handler(request: Request, e: LLMProviderError) -> JSONResponse:
            """
            Handle upstream LLM provider errors and return sanitized HTTP 500 responses.

            :param request: Incoming HTTP request triggering the service failure.
            :param e: Upstream LLM domain provider exception.

            :return: JSONResponse containing a generic user-facing error message.
            """
            self.log.exception("provider_call_failed", error=repr(e), exc_info=e)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "An error occurred while generating the estimation. Please try again later."},
            )

        @app.exception_handler(Exception)
        async def general_exception_handler(request: Request, e: Exception) -> JSONResponse:
            """
            General exception handler for unhandled exceptions.
            Ensures sensitive error details are not exposed in production.

            :param request: Incoming HTTP request.
            :param e: Unhandled exception instance.

            :return: JSONResponse with HTTP 500 status code.
            """
            request_id = getattr(request.state, "request_id", None)
            log_kwargs: dict[str, Any] = {"error": repr(e), "exc_info": e}
            headers: dict[str, str] | None = None
            if isinstance(request_id, str) and request_id:
                log_kwargs["request_id"] = request_id
                headers = {"X-Request-ID": request_id}
            self.log.exception("unhandled_server_exception", **log_kwargs)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "Unexpected server error"},
                headers=headers,
            )

    def _register_cors_middleware(self, app: FastAPI) -> None:
        """
        Register CORS (Cross-Origin Resource Sharing) middleware with specific origins, methods, and headers.

        :param app: FastAPI application instance to attach middleware to.
        """
        origins = [
            "http://localhost",
            "http://127.0.0.1",
        ]

        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,  # Only allow browser requests from local dev origins
            allow_credentials=True,  # Permit cookies and auth headers in cross-origin requests
            allow_methods=["*"],  # Allow all HTTP methods (GET, POST, OPTIONS, etc.)
            allow_headers=["*"],  # Allow all client request headers (e.g., X-API-Key, X-Request-ID)
            expose_headers=["X-Request-ID", "Retry-After"],  # Let browser JS read these response headers
        )

        self.log.info("cors_middleware_registered")

    def _register_request_id_middleware(self, app: FastAPI) -> None:
        """
        Register HTTP middleware that correlates every request with ``X-Request-ID``.

        Reads a caller-supplied ``X-Request-ID`` or generates a UUIDv4 fallback, binds
        ``request_id`` into ``structlog.contextvars`` inside a ``try ... finally`` block
        so context never leaks across requests, and echoes ``X-Request-ID`` on responses.

        :param app: FastAPI application instance to attach middleware to.
        """

        @app.middleware("http")
        async def request_id_middleware(
            request: Request,
            call_next: Callable[[Request], Awaitable[Response]],
        ) -> Response:
            """
            Bind ``request_id`` for the active request and echo ``X-Request-ID`` on exit.

            :param request: Incoming HTTP request.
            :param call_next: Downstream ASGI (Asynchronous Server Gateway Interface) request handler.

            :return: HTTP response carrying the ``X-Request-ID`` header.
            """
            raw_header = request.headers.get("X-Request-ID", "").strip()
            request_id = raw_header or str(uuid4())
            request.state.request_id = request_id
            structlog.contextvars.bind_contextvars(request_id=request_id)
            try:
                response = await call_next(request)
            finally:
                structlog.contextvars.unbind_contextvars("request_id")
            response.headers["X-Request-ID"] = request_id
            return response


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Application factory producing a fully configured FastAPI instance.

    :param settings: Optional Settings configuration instance.

    :return: Configured FastAPI application instance.
    """
    return Server(settings=settings).app
