# tests/dependencies/test_rag_dependencies.py
"""
Unit tests for RAG DI (Dependency Injection) factories in ``rag_dependencies.py``.

Covers ``get_chunker_registry``, ``get_rag_ingestor``, ``get_semantic_retriever``,
``get_rag_estimator``, ``get_rate_limiter``, ``get_idempotency_store``,
``require_retrieval_rate_limit``, and ``require_estimate_rate_limit``.
"""

# --- Python Standard Library ---
import sys
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
from fastapi import FastAPI, Request
from pydantic import SecretStr
import pytest

# --- App modules ---
from aie_estimator.api.rag.rate_limiting import RateLimiter
from aie_estimator.dependencies.rag_dependencies import (
    get_chunker_registry,
    get_idempotency_store,
    get_query_router,
    get_query_transformer,
    get_rag_estimator,
    get_rag_ingestor,
    get_rate_limiter,
    get_reranker,
    get_semantic_retriever,
    require_estimate_rate_limit,
    require_retrieval_rate_limit,
)
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.estimator import RagEstimator
from aie_estimator.generation.rag.idempotency import IdempotencyStore
from aie_estimator.generation.rag.ingestor import RagIngestor
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.query_transform import QueryTransformer
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.generation.rag.router import QueryRouter
from aie_estimator.settings import Environment, Settings


def _make_request_with_app(
    *,
    api_key: str | None = None,
    app: FastAPI | None = None,
) -> Request:
    """
    Build a minimal Starlette ``Request`` attached to a FastAPI ``app.state`` container.

    :param api_key: Optional ``X-API-Key`` header value.
    :param app: Optional existing ``FastAPI`` application whose state should be shared.

    :return: Configured ``Request`` instance.
    """
    headers = [(b"x-api-key", api_key.encode("utf-8"))] if api_key is not None else []
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/retrieval/search",
            "headers": headers,
            "client": ("127.0.0.1", 8080),
            "query_string": b"",
            "app": app if app is not None else FastAPI(),
        }
    )


@pytest.mark.parametrize(
    "with_credentials",
    [False, True],
    ids=["without-credentials", "with-credentials"],
)
def test_get_chunker_registry_gates_credentialed_strategies(with_credentials: bool) -> None:
    """
    GIVEN optional embedder, Anthropic client, and LLM API key settings
    WHEN get_chunker_registry is invoked
    THEN local strategies are always populated and credential-gated strategies resolve only when configured.

    :param with_credentials: Whether embedder, Anthropic client, and OpenAI key are provided.
    """
    embedder = MagicMock(spec=OpenAIEmbedder) if with_credentials else None
    anthropic_client = MagicMock(spec=AsyncAnthropic) if with_credentials else None
    settings = Settings(
        app_env=Environment.TEST,
        openai_api_key="sk-test-key" if with_credentials else None,
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )

    registry = get_chunker_registry(
        embedder=embedder,
        anthropic_client=anthropic_client,
        settings=settings,
    )

    assert registry["structural"] is not None
    assert registry["recursive"] is not None
    assert registry["hierarchical"] is not None
    assert (registry["semantic"] is not None) is with_credentials
    assert (registry["propositional"] is not None) is with_credentials
    assert (registry["contextual_retrieval"] is not None) is with_credentials


def test_get_rag_ingestor_constructs_ingestor() -> None:
    """
    GIVEN a VectorStoreRepository, chunker registry, embedder, and settings
    WHEN get_rag_ingestor is invoked
    THEN a configured RagIngestor instance is returned.
    """
    repository = MagicMock(spec=VectorStoreRepository)
    embedder = MagicMock(spec=OpenAIEmbedder)
    settings = Settings(app_env=Environment.TEST)

    ingestor = get_rag_ingestor(
        repository=repository,
        chunker_registry={},
        embedder=embedder,
        settings=settings,
    )

    assert isinstance(ingestor, RagIngestor)


def test_get_semantic_retriever_constructs_retriever() -> None:
    """
    GIVEN a VectorStoreRepository, optional OpenAIEmbedder, CrossEncoderReranker, and Settings
    WHEN get_semantic_retriever is invoked
    THEN a configured SemanticRetriever instance is returned with HNSW, discipline, RRF, and reranker settings wired.
    """
    repository = MagicMock(spec=VectorStoreRepository)
    embedder = MagicMock(spec=OpenAIEmbedder)
    reranker = CrossEncoderReranker(model_name="cross-encoder/test-model")
    settings = Settings(
        app_env=Environment.TEST,
        hnsw_iterative_scan="relaxed_order",
        hnsw_ef_search=80,
        retrieval_distance_threshold=0.45,
        retrieval_max_chunks_per_document=3,
        retrieval_recall_top_k=75,
        retrieval_rrf_k=30,
        reranker_enabled=True,
        temporal_decay_enabled=True,
        temporal_decay_half_life_days=365,
    )

    retriever = get_semantic_retriever(
        repository=repository,
        embedder=embedder,
        reranker=reranker,
        settings=settings,
    )

    assert isinstance(retriever, SemanticRetriever)
    assert retriever.iterative_scan == "relaxed_order"
    assert retriever.ef_search == 80
    assert retriever.distance_threshold == 0.45
    assert retriever.max_chunks_per_document == 3
    assert retriever.recall_top_k == 75
    assert retriever.rrf_k == 30
    assert retriever.reranker_enabled is True
    assert retriever.temporal_decay_enabled is True
    assert retriever.temporal_decay_half_life_days == 365
    assert retriever._reranker is reranker


def test_get_reranker_caches_on_app_state_and_rebuilds_on_model_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN Settings with reranker_model and an unimportable sentence_transformers sentinel
    WHEN get_reranker runs on the same and different FastAPI app.state instances
    THEN matching models reuse the singleton, model changes rebuild it, and weights are not loaded lazily.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # type: ignore[arg-type]
    app_one = FastAPI()
    request_one = _make_request_with_app(app=app_one)
    settings = Settings(app_env=Environment.TEST, reranker_model="cross-encoder/model-a")

    reranker_a = get_reranker(request=request_one, settings=settings)
    reranker_b = get_reranker(request=request_one, settings=settings)
    assert isinstance(reranker_a, CrossEncoderReranker)
    assert reranker_a is reranker_b
    assert reranker_a.model_name == "cross-encoder/model-a"
    assert app_one.state.reranker is reranker_a

    updated_settings = Settings(app_env=Environment.TEST, reranker_model="cross-encoder/model-b")
    reranker_c = get_reranker(request=request_one, settings=updated_settings)
    assert reranker_c is not reranker_a
    assert reranker_c.model_name == "cross-encoder/model-b"
    assert app_one.state.reranker is reranker_c

    request_two = _make_request_with_app(app=FastAPI())
    assert get_reranker(request=request_two, settings=settings) is not reranker_a


def test_get_rag_estimator_returns_none_without_reformulator_and_wires_settings() -> None:
    """
    GIVEN an optional QueryReformulator, SemanticRetriever, Settings, and IdempotencyStore
    WHEN get_rag_estimator is invoked
    THEN it returns None when reformulator is None and wires Settings bounds and IdempotencyStore otherwise.
    """
    retriever = MagicMock(spec=SemanticRetriever)
    idempotency_store = MagicMock(spec=IdempotencyStore)
    settings = Settings(
        app_env=Environment.TEST,
        rag_generation_model="reasoner-deep",
        rag_output_generation_max_tokens=4096,
        rag_input_context_max_tokens=2048,
        rag_context_use_u_pattern=False,
    )

    assert (
        get_rag_estimator(
            reformulator=None,
            retriever=retriever,
            settings=settings,
            idempotency_store=idempotency_store,
        )
        is None
    )

    reformulator = MagicMock(spec=QueryReformulator)
    estimator = get_rag_estimator(
        reformulator=reformulator,
        retriever=retriever,
        settings=settings,
        idempotency_store=idempotency_store,
    )

    assert isinstance(estimator, RagEstimator)
    assert estimator.model == "reasoner-deep"
    assert estimator.max_output_generation_tokens == 4096
    assert estimator.max_input_context_tokens == 2048
    assert estimator.use_u_pattern is False


@pytest.mark.anyio
async def test_rag_security_app_state_singletons_cache_and_rebuild_on_config_change() -> None:
    """
    GIVEN Settings with Redis host, port, and idempotency TTL
    WHEN get_rate_limiter and get_idempotency_store run against the same FastAPI app.state
    THEN matching settings reuse cached instances, config changes rebuild them, and separate apps stay isolated.
    """
    app_one = FastAPI()
    request_one = _make_request_with_app(app=app_one)
    settings = Settings(
        app_env=Environment.TEST,
        redis_host="redis.test",
        redis_port=6380,
        idempotency_ttl_seconds=3600,
    )

    limiter_a = get_rate_limiter(request=request_one, settings=settings)
    limiter_b = get_rate_limiter(request=request_one, settings=settings)
    assert limiter_a is limiter_b
    assert isinstance(limiter_a, RateLimiter)
    assert app_one.state.rate_limiter is limiter_a

    store_a = get_idempotency_store(request=request_one, settings=settings)
    store_b = get_idempotency_store(request=request_one, settings=settings)
    assert store_a is store_b
    assert isinstance(store_a, IdempotencyStore)
    assert store_a.ttl_seconds == 3600
    assert app_one.state.idempotency_store is store_a

    # Changing Redis port rebuilds singletons cleanly, and a separate FastAPI app gets isolated instances.
    updated_settings = Settings(
        app_env=Environment.TEST,
        redis_host="redis.test",
        redis_port=6381,
        idempotency_ttl_seconds=7200,
    )
    assert get_rate_limiter(request=request_one, settings=updated_settings) is not limiter_a
    assert get_idempotency_store(request=request_one, settings=updated_settings) is not store_a

    request_two = _make_request_with_app(app=FastAPI())
    assert get_rate_limiter(request=request_two, settings=settings) is not limiter_a
    await limiter_a.close()
    await store_a.close()


@pytest.mark.anyio
async def test_rate_limit_dependencies_forward_scope_identifier_and_limit() -> None:
    """
    GIVEN incoming Requests with X-API-Key and custom rate limits in Settings
    WHEN require_retrieval_rate_limit and require_estimate_rate_limit run
    THEN RateLimiter.check is awaited with the matching scope, API key identifier, and configured ceiling.
    """
    limiter = MagicMock(spec=RateLimiter)
    limiter.check = AsyncMock(return_value=None)
    settings = Settings(
        app_env=Environment.TEST,
        retrieval_rate_limit_per_minute=75,
        estimate_rate_limit_per_minute=15,
    )
    request = _make_request_with_app(api_key="caller-key-1")

    await require_retrieval_rate_limit(request=request, limiter=limiter, settings=settings)
    limiter.check.assert_awaited_with(scope="retrieval", identifier="caller-key-1", limit=75)

    await require_estimate_rate_limit(request=request, limiter=limiter, settings=settings)
    limiter.check.assert_awaited_with(scope="estimate", identifier="caller-key-1", limit=15)


def test_get_query_transformer_di_gating() -> None:
    """
    GIVEN Settings with no chat LLM keys, blank key, or a valid provider key
    WHEN get_query_transformer is invoked
    THEN it returns None when credentials are unset/blank and a configured QueryTransformer when a key is present.
    """
    no_keys_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )
    assert get_query_transformer(settings=no_keys_settings) is None

    blank_key_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=SecretStr("   "),
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )
    assert get_query_transformer(settings=blank_key_settings) is None

    configured_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=SecretStr("sk-test-key"),
        query_transform_model="reasoner-deep",
        query_transform_max_tokens=2048,
        query_transform_max_subqueries=3,
    )
    transformer = get_query_transformer(settings=configured_settings)
    assert isinstance(transformer, QueryTransformer)
    assert transformer.model == "reasoner-deep"
    assert transformer.max_tokens == 2048
    assert transformer.max_subqueries == 3


def test_get_query_router_di_gating() -> None:
    """
    GIVEN Settings with no chat LLM keys, blank key, or a valid provider key
    WHEN get_query_router is invoked
    THEN it returns None when credentials are unset/blank and a configured QueryRouter when a key is present.
    """
    no_keys_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )
    assert get_query_router(settings=no_keys_settings) is None

    blank_key_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=SecretStr("   "),
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )
    assert get_query_router(settings=blank_key_settings) is None

    configured_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=SecretStr("sk-test-key"),
        router_model="claude-haiku-5-5",
        router_max_tokens=1024,
    )
    router = get_query_router(settings=configured_settings)
    assert isinstance(router, QueryRouter)
    assert router.model == "claude-haiku-5-5"
    assert router.max_tokens == 1024
