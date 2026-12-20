# Dependency Injection & Application Factory

## Overview

The application implements the Application Factory pattern in [`server.py`](../backend/src/aie_estimator/server.py) and a centralized Composition Root in [`dependencies/`](../backend/src/aie_estimator/dependencies/__init__.py) (split into `common_dependencies`, `persistence_dependencies`, `rag_dependencies`, `estimations_dependencies`, and `ingestion_dependencies`). This architecture decouples the HTTP transport layer from domain orchestration, eliminates shared mutable singletons across test executions, and enables deterministic mocking via FastAPI's `app.dependency_overrides`.

Layer flow:
`create_app()` ([`server.py`](../backend/src/aie_estimator/server.py)) → Route Handlers ([`api/`](../backend/src/aie_estimator/api/)) → `Depends(get_estimation_service)` ([`dependencies/estimations_dependencies.py`](../backend/src/aie_estimator/dependencies/estimations_dependencies.py)) → [`EstimationService`](../backend/src/aie_estimator/domain/estimations_service.py).

---

## Usage Examples

### 1. Application Factory Instantiation

```python
from aie_estimator.server import create_app
from aie_estimator.settings import Settings

# Default configuration from environment variables
app = create_app()

# Custom settings for isolated environments or tests
custom_app = create_app(settings=Settings(server_port=9000))
```

### 2. Injecting `EstimationService` into Route Handlers

```python
from fastapi import APIRouter, Depends
from aie_estimator.dependencies import get_estimation_service
from aie_estimator.schemas.estimations import EstimationRequest, EstimationResponse
from aie_estimator.domain.estimations_service import EstimationService

router = APIRouter(prefix="/api/v1")


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(
        request: EstimationRequest,
        service: EstimationService = Depends(get_estimation_service),
) -> EstimationResponse:
    return await service.generate_estimation(request)
```

### 3. Overriding Dependencies in Tests

```python
from unittest.mock import AsyncMock
from aie_estimator.dependencies import get_estimation_service
from aie_estimator.domain.estimations_service import EstimationService

mock_service = AsyncMock(spec=EstimationService)
client.app.dependency_overrides[get_estimation_service] = lambda: mock_service
```

---

## Technical Considerations

1. **Separation of Concerns**: [`Settings`](../backend/src/aie_estimator/settings.py) is consumed only at the factory (`create_app`) and Composition Root ([`dependencies/`](../backend/src/aie_estimator/dependencies/__init__.py)). Domain services receive concrete collaborators (`exact_cache`, `semantic_cache`, `moderation_client`) rather than entire settings instances.
2. **Factory Invocation**: ASGI entry points ([`__main__.py`](../backend/src/aie_estimator/__main__.py)) invoke Uvicorn using the factory string (`"aie_estimator.server:create_app"`, `factory=True`), eliminating module-level singleton state.
3. **Test Isolation & Lifespan State**: Cached singleton factories in [`dependencies/`](../backend/src/aie_estimator/dependencies/__init__.py) (including `get_openai_client` with `max_retries=0`, `get_anthropic_client`, and `get_embedder`, returning `None` when their API keys are unset) use `@lru_cache(maxsize=1)` and are cleared before and after each test via `_clear_all_caches()` in [`conftest.py`](../backend/tests/conftest.py); in [`rag_dependencies.py`](../backend/src/aie_estimator/dependencies/rag_dependencies.py), `get_chunker_registry() -> dict[ChunkingStrategy, Chunker | None]` constructs stateless instances for all six strategies (returning `None` for `semantic`, `propositional`, or `contextual_retrieval` when required credentials are unset), `get_rag_ingestor()` wires `RagIngestor` with `get_vector_store_repository`, `get_chunker_registry`, `get_embedder`, and `get_settings`, `get_reranker()` caches a lazy [`CrossEncoderReranker`](../backend/src/aie_estimator/generation/rag/reranker.py) on `request.app.state` keyed by `settings.reranker_model`, `get_semantic_retriever()` wires `SemanticRetriever` with `get_vector_store_repository`, `get_embedder`, `get_reranker`, and retrieval/RRF/rerank/temporal-decay `Settings` defaults, `get_query_transformer()`, `get_query_router()`, and `get_query_reformulator()` return `QueryTransformer`, `QueryRouter`, and `QueryReformulator` when at least one chat LLM key is set (or `None`), and `get_rag_estimator()` wires `RagEstimator` with `get_query_reformulator`, `get_semantic_retriever`, `get_settings`, and `get_idempotency_store` (returning `None` when `get_query_reformulator()` is `None`). App-state singletons (`get_rate_limiter`, `get_idempotency_store`, and `get_reranker`, paired with `require_retrieval_rate_limit` and `require_estimate_rate_limit`) are cached on `request.app.state` and closed/reset on `Server.lifespan` exit. Lifespan-owned PostgreSQL pooling (`app.state.db_pool`) is resolved via `get_db_pool`, `get_jobs_repository`, `get_mappings_repository`, `get_quarantined_records_repository`, `get_vector_store_repository`, and `get_pii_pseudonymizer` (which returns `None` before loading `spaCy` or touching `db_pool` when `pii_pseudonymization_enabled` is `False`), raising `ConnectionError` when unconfigured.
4. **Centralized Exception Handling & Correlation**: [`Server._register_exception_handlers`](../backend/src/aie_estimator/server.py) maps domain exceptions to consistent HTTP status codes across all routers: `InputGuardrailViolation` (`400`), `SessionNotFoundError` (`404`), `RequestValidationError` and `AttachmentExtractionError` (`422`), `RateLimitExceededError` (`429` with `Retry-After`), `LLMProviderError` (`500`), and `ConnectionError` / `psycopg.Error` (`503`). `Server._register_request_id_middleware` correlates every request with `X-Request-ID` (including HTTP `500` responses).
