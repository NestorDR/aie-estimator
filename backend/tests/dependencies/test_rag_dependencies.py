# tests/dependencies/test_rag_dependencies.py
"""Unit tests for RAG embedder and chunker registry dependency factories."""

# --- Python Standard Library ---
from unittest.mock import MagicMock

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
import pytest

# --- App modules ---
from aie_estimator.dependencies.rag_dependencies import (
    get_chunker_registry,
    get_rag_estimator,
    get_rag_ingestor,
    get_semantic_retriever,
)
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.estimator import RagEstimator
from aie_estimator.generation.rag.ingestor import RagIngestor
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.settings import Environment, Settings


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
    GIVEN a VectorStoreRepository, optional OpenAIEmbedder, and Settings
    WHEN get_semantic_retriever is invoked
    THEN a configured SemanticRetriever instance is returned with HNSW and retrieval discipline settings wired.
    """
    repository = MagicMock(spec=VectorStoreRepository)
    embedder = MagicMock(spec=OpenAIEmbedder)
    settings = Settings(
        app_env=Environment.TEST,
        hnsw_iterative_scan="relaxed_order",
        hnsw_ef_search=80,
        retrieval_distance_threshold=0.45,
        retrieval_max_chunks_per_budget=3,
    )

    retriever = get_semantic_retriever(repository=repository, embedder=embedder, settings=settings)

    assert isinstance(retriever, SemanticRetriever)
    assert retriever.iterative_scan == "relaxed_order"
    assert retriever.ef_search == 80
    assert retriever.distance_threshold == 0.45
    assert retriever.max_chunks_per_budget == 3


def test_get_rag_estimator_returns_none_without_reformulator_and_wires_settings() -> None:
    """
    GIVEN an optional QueryReformulator, SemanticRetriever, and Settings
    WHEN get_rag_estimator is invoked
    THEN it returns None when reformulator is None and wires Settings bounds into RagEstimator otherwise.
    """
    retriever = MagicMock(spec=SemanticRetriever)
    settings = Settings(
        app_env=Environment.TEST,
        rag_generation_model="reasoner-deep",
        rag_output_generation_max_tokens=4096,
        rag_input_context_max_tokens=2048,
        rag_context_use_u_pattern=False,
    )

    assert get_rag_estimator(reformulator=None, retriever=retriever, settings=settings) is None

    reformulator = MagicMock(spec=QueryReformulator)
    estimator = get_rag_estimator(reformulator=reformulator, retriever=retriever, settings=settings)

    assert isinstance(estimator, RagEstimator)
    assert estimator.model == "reasoner-deep"
    assert estimator.max_output_generation_tokens == 4096
    assert estimator.max_input_context_tokens == 2048
    assert estimator.use_u_pattern is False
