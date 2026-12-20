# src/aie_estimator/dependencies/rag_dependencies.py
"""
Composition Root for FastAPI RAG (Retrieval-Augmented Generation) dependencies.

Assembles the retrieval, ingestion, estimation, and API protection components from
application settings and shared request state. Heavyweight models and Redis clients are
cached on ``app.state`` so they are initialized once per application lifecycle, while
credential-gated services resolve to ``None`` when their API keys are missing so startup
succeeds and endpoints can fail safely or return HTTP 503.
"""

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
from fastapi import Depends, Request
from openai import AsyncOpenAI

# --- App modules ---
from aie_estimator.api.rag.rate_limiting import RateLimiter, api_key_identifier
from aie_estimator.dependencies.common_dependencies import (
    get_anthropic_client,
    get_openai_client,
    get_settings,
)
from aie_estimator.dependencies.persistence_dependencies import get_vector_store_repository
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.chunking.strategies.contextual_retrieval import ContextualRetrievalChunker
from aie_estimator.generation.rag.chunking.strategies.hierarchical import HierarchicalChunker
from aie_estimator.generation.rag.chunking.strategies.propositional import PropositionalChunker
from aie_estimator.generation.rag.chunking.strategies.recursive import RecursiveChunker
from aie_estimator.generation.rag.chunking.strategies.semantic import SemanticChunker
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.estimator import RagEstimator
from aie_estimator.generation.rag.idempotency import IdempotencyStore
from aie_estimator.generation.rag.ingestor import RagIngestor
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.query_transform import QueryTransformer
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.generation.rag.router import QueryRouter
from aie_estimator.schemas.embeddings import ChunkingStrategy
from aie_estimator.settings import Settings
from aie_estimator.utils.constants import PROVIDER_PREFIXES


def get_embedder(
    client: AsyncOpenAI | None = Depends(get_openai_client),
) -> OpenAIEmbedder | None:
    """
    Construct the async ``OpenAIEmbedder`` when an OpenAI client is available.

    :param client: Optional ``AsyncOpenAI`` client from ``get_openai_client``.

    :return: Configured ``OpenAIEmbedder``, or ``None`` when ``OPENAI_API_KEY`` is missing.
    """
    if client is None:
        return None
    return OpenAIEmbedder(client=client)


def _has_any_llm_api_key(settings: Settings) -> bool:
    """
    Check whether at least one chat LLM provider key is configured for LiteLLM/native dispatch.

    :param settings: Application settings instance.

    :return: ``True`` if any provider key is non-empty, ``False`` otherwise.
    """
    # Inspect SecretStr attributes dynamically so whitespace-only/empty keys are treated as unset.
    return any(
        bool((secret := getattr(settings, f"{provider}_api_key", None)) and secret.get_secret_value().strip())
        for provider in PROVIDER_PREFIXES
    )


def get_chunker_registry(
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
    anthropic_client: AsyncAnthropic | None = Depends(get_anthropic_client),
    settings: Settings = Depends(get_settings),
) -> dict[ChunkingStrategy, Chunker | None]:
    """
    Construct the strategy-keyed chunker registry used by the embedding ingest endpoint.

    Strategies whose required provider credentials are unset resolve to ``None`` so
    the router returns HTTP 503 rather than failing with ``KeyError``.

    :param embedder: Optional ``OpenAIEmbedder`` for ``semantic`` chunking.
    :param anthropic_client: Optional ``AsyncAnthropic`` client for ``contextual_retrieval``.
    :param settings: Application settings used to check LLM provider availability.

    :return: Mapping from every ``ChunkingStrategy`` name to a ``Chunker`` or ``None``.
    """
    return {
        "structural": JSONStructuralChunker(),
        "recursive": RecursiveChunker(),
        "hierarchical": HierarchicalChunker(),
        "semantic": SemanticChunker(embedder=embedder) if embedder is not None else None,
        "propositional": PropositionalChunker() if _has_any_llm_api_key(settings) else None,
        "contextual_retrieval": (
            ContextualRetrievalChunker(client=anthropic_client) if anthropic_client is not None else None
        ),
    }


def get_rag_ingestor(
    repository: VectorStoreRepository = Depends(get_vector_store_repository),
    chunker_registry: dict[ChunkingStrategy, Chunker | None] = Depends(get_chunker_registry),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
    settings: Settings = Depends(get_settings),
) -> RagIngestor:
    """
    Construct the transactional ``RagIngestor`` bound to the active vector store repository.

    :param repository: Atomic PostgreSQL + pgvector repository.
    :param chunker_registry: Strategy-keyed chunker mapping.
    :param embedder: Optional ``OpenAIEmbedder`` (``None`` when ``OPENAI_API_KEY`` is unset).
    :param settings: Application settings providing ``embedding_model``.

    :return: Configured ``RagIngestor`` instance.
    """
    return RagIngestor(
        repository=repository,
        chunker_registry=chunker_registry,
        embedder=embedder,
        embedding_model=settings.embedding_model,
    )


def get_reranker(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> CrossEncoderReranker:
    """
    Return the app-scoped ``CrossEncoderReranker`` singleton stored on ``request.app.state``.

    Rebuilds the wrapper when ``reranker_model`` changes in settings while keeping model
    weight loading lazy until the first actual scoring call.

    :param request: Incoming HTTP request providing ``app.state`` storage.
    :param settings: Application settings providing ``reranker_model``.

    :return: Configured ``CrossEncoderReranker`` instance bound to the application state.
    """
    # Keep the wrapper on app.state so loaded model weights stay cached across requests,
    # rebuilding only when RERANKER_MODEL changes in settings.
    reranker: CrossEncoderReranker | None = getattr(request.app.state, "reranker", None)
    if reranker is None or reranker.model_name != settings.reranker_model:
        reranker = CrossEncoderReranker(model_name=settings.reranker_model)
        request.app.state.reranker = reranker
    return reranker


def get_semantic_retriever(
    repository: VectorStoreRepository = Depends(get_vector_store_repository),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
    reranker: CrossEncoderReranker = Depends(get_reranker),
    settings: Settings = Depends(get_settings),
) -> SemanticRetriever:
    """
    Construct the ``SemanticRetriever`` bound to the active vector store repository.

    :param repository: PostgreSQL + pgvector repository for cosine-distance queries.
    :param embedder: Optional ``OpenAIEmbedder`` (``None`` when ``OPENAI_API_KEY`` is unset).
    :param reranker: App-scoped ``CrossEncoderReranker`` singleton for optional second-stage scoring.
    :param settings: Application settings providing HNSW (Hierarchical Navigable Small World), retrieval discipline, RRF (Reciprocal Rank Fusion), reranker, and temporal-decay defaults.

    :return: Configured ``SemanticRetriever`` instance.
    """
    return SemanticRetriever(
        repository=repository,
        embedder=embedder,
        reranker=reranker,
        reranker_enabled=settings.reranker_enabled,
        recall_top_k=settings.retrieval_recall_top_k,
        rrf_k=settings.retrieval_rrf_k,
        iterative_scan=settings.hnsw_iterative_scan,
        ef_search=settings.hnsw_ef_search,
        distance_threshold=settings.retrieval_distance_threshold,
        max_chunks_per_document=settings.retrieval_max_chunks_per_document,
        temporal_decay_enabled=settings.temporal_decay_enabled,
        temporal_decay_half_life_days=settings.temporal_decay_half_life_days,
    )


def get_query_reformulator(
    settings: Settings = Depends(get_settings),
) -> QueryReformulator | None:
    """
    Construct the ``QueryReformulator`` when at least one chat LLM provider key is configured.

    :param settings: Application settings providing model, token budget, and provider API keys.

    :return: Configured ``QueryReformulator``, or ``None`` when no chat LLM key is set.
    """
    if not _has_any_llm_api_key(settings):
        return None
    return QueryReformulator(
        model=settings.query_reformulator_model,
        max_tokens=settings.query_reformulator_max_tokens,
    )


def get_query_transformer(
    settings: Settings = Depends(get_settings),
) -> QueryTransformer | None:
    """
    Construct the ``QueryTransformer`` when at least one chat LLM provider key is configured.

    :param settings: Application settings providing model, token budget, sub-query ceiling, and provider API keys.

    :return: Configured ``QueryTransformer``, or ``None`` when no chat LLM key is set.
    """
    if not _has_any_llm_api_key(settings):
        return None
    return QueryTransformer(
        model=settings.query_transform_model,
        max_tokens=settings.query_transform_max_tokens,
        max_subqueries=settings.query_transform_max_subqueries,
    )


def get_query_router(
    settings: Settings = Depends(get_settings),
) -> QueryRouter | None:
    """
    Construct the ``QueryRouter`` when at least one chat LLM provider key is configured.

    :param settings: Application settings providing router model, token budget, and provider API keys.

    :return: Configured ``QueryRouter``, or ``None`` when no chat LLM key is set.
    """
    if not _has_any_llm_api_key(settings):
        return None
    return QueryRouter(
        model=settings.router_model,
        max_tokens=settings.router_max_tokens,
    )


def get_rate_limiter(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> RateLimiter:
    """
    Return the app-scoped ``RateLimiter`` singleton stored on ``request.app.state``.

    Rebuilds the instance if ``redis_host`` or ``redis_port`` changed (for example,
    after environment overrides in tests).

    :param request: Incoming HTTP request providing ``app.state`` storage.
    :param settings: Application settings providing Redis host and port.

    :return: Configured ``RateLimiter`` instance bound to the application state.
    """
    config = (settings.redis_host, settings.redis_port)
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    cached_config: tuple[str, int] | None = getattr(request.app.state, "rate_limiter_config", None)
    if limiter is None or cached_config != config:
        limiter = RateLimiter.from_host_port(
            host=settings.redis_host,
            port=settings.redis_port,
        )
        request.app.state.rate_limiter = limiter
        request.app.state.rate_limiter_config = config
    return limiter


async def require_retrieval_rate_limit(
    request: Request,
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Enforce the per-key fixed-window rate limit for retrieval endpoints.

    :param request: Incoming HTTP request used to extract caller identifier.
    :param limiter: App-scoped ``RateLimiter`` instance.
    :param settings: Application settings providing ``retrieval_rate_limit_per_minute``.

    :raises RateLimitExceededError: If the caller exceeds ``retrieval_rate_limit_per_minute``.
    """
    await limiter.check(
        scope="retrieval",
        identifier=api_key_identifier(request),
        limit=settings.retrieval_rate_limit_per_minute,
    )


async def require_estimate_rate_limit(
    request: Request,
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Enforce the per-key fixed-window rate limit for RAG estimation endpoints.

    :param request: Incoming HTTP request used to extract caller identifier.
    :param limiter: App-scoped ``RateLimiter`` instance.
    :param settings: Application settings providing ``estimate_rate_limit_per_minute``.

    :raises RateLimitExceededError: If the caller exceeds ``estimate_rate_limit_per_minute``.
    """
    await limiter.check(
        scope="estimate",
        identifier=api_key_identifier(request),
        limit=settings.estimate_rate_limit_per_minute,
    )


def get_idempotency_store(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> IdempotencyStore:
    """
    Return the app-scoped ``IdempotencyStore`` singleton stored on ``request.app.state``.

    Rebuilds the instance when Redis connection parameters or ``idempotency_ttl_seconds`` change.

    :param request: Incoming HTTP request providing ``app.state`` storage.
    :param settings: Application settings providing Redis connection and TTL defaults.

    :return: Configured ``IdempotencyStore`` instance bound to the application state.
    """
    config = (settings.redis_host, settings.redis_port, settings.idempotency_ttl_seconds)
    store: IdempotencyStore | None = getattr(request.app.state, "idempotency_store", None)
    cached_config: tuple[str, int, int] | None = getattr(request.app.state, "idempotency_store_config", None)
    if store is None or cached_config != config:
        store = IdempotencyStore.from_host_port(
            host=settings.redis_host,
            port=settings.redis_port,
            ttl_seconds=settings.idempotency_ttl_seconds,
        )
        request.app.state.idempotency_store = store
        request.app.state.idempotency_store_config = config
    return store


def get_rag_estimator(
    reformulator: QueryReformulator | None = Depends(get_query_reformulator),
    retriever: SemanticRetriever = Depends(get_semantic_retriever),
    settings: Settings = Depends(get_settings),
    idempotency_store: IdempotencyStore = Depends(get_idempotency_store),
) -> RagEstimator | None:
    """
    Construct the ``RagEstimator`` when a ``QueryReformulator`` is available.

    :param reformulator: Optional ``QueryReformulator`` (``None`` when no chat LLM key is set).
    :param retriever: Configured ``SemanticRetriever`` bound to the vector store.
    :param settings: Application settings providing context budget, ordering, and generation model defaults.
    :param idempotency_store: App-scoped ``IdempotencyStore`` for retry-safe request caching.

    :return: Configured ``RagEstimator``, or ``None`` when no chat LLM key is set.
    """
    if reformulator is None:
        return None
    return RagEstimator(
        reformulator=reformulator,
        retriever=retriever,
        model=settings.rag_generation_model,
        max_output_generation_tokens=settings.rag_output_generation_max_tokens,
        max_input_context_tokens=settings.rag_input_context_max_tokens,
        use_u_pattern=settings.rag_context_use_u_pattern,
        idempotency_store=idempotency_store,
    )

