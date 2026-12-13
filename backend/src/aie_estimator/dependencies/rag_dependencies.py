# src/aie_estimator/dependencies/rag_dependencies.py
"""RAG embedding and chunking strategy factories for FastAPI dependency injection.

Wires ``OpenAIEmbedder`` and the strategy-keyed chunker registry while keeping credential-gated
strategies optional (``None`` when required keys are unset) so routers return HTTP 503 instead
of failing at startup.
"""

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
from fastapi import Depends
from openai import AsyncOpenAI

# --- App modules ---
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
from aie_estimator.generation.rag.ingestor import RagIngestor
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.retriever import SemanticRetriever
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


def get_semantic_retriever(
    repository: VectorStoreRepository = Depends(get_vector_store_repository),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
    settings: Settings = Depends(get_settings),
) -> SemanticRetriever:
    """
    Construct the ``SemanticRetriever`` bound to the active vector store repository.

    :param repository: PostgreSQL + pgvector repository for cosine-distance queries.
    :param embedder: Optional ``OpenAIEmbedder`` (``None`` when ``OPENAI_API_KEY`` is unset).
    :param settings: Application settings providing HNSW and retrieval discipline defaults.

    :return: Configured ``SemanticRetriever`` instance.
    """
    return SemanticRetriever(
        repository=repository,
        embedder=embedder,
        iterative_scan=settings.hnsw_iterative_scan,
        ef_search=settings.hnsw_ef_search,
        distance_threshold=settings.retrieval_distance_threshold,
        max_chunks_per_budget=settings.retrieval_max_chunks_per_budget,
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


def get_rag_estimator(
    reformulator: QueryReformulator | None = Depends(get_query_reformulator),
    retriever: SemanticRetriever = Depends(get_semantic_retriever),
    settings: Settings = Depends(get_settings),
) -> RagEstimator | None:
    """
    Construct the ``RagEstimator`` when a ``QueryReformulator`` is available.

    :param reformulator: Optional ``QueryReformulator`` (``None`` when no chat LLM key is set).
    :param retriever: Configured ``SemanticRetriever`` bound to the vector store.
    :param settings: Application settings providing context budget, ordering, and generation model defaults.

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
    )

