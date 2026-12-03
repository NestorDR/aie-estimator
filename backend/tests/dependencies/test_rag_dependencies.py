# tests/dependencies/test_rag_dependencies.py
"""Unit tests for RAG embedder and chunker registry dependency factories."""

# --- Python Standard Library ---
from unittest.mock import MagicMock

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
import pytest

# --- App modules ---
from aie_estimator.dependencies.rag_dependencies import get_chunker_registry, get_rag_ingest_service
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.ingest_service import RagIngestService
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


def test_get_rag_ingest_service_constructs_service() -> None:
    """
    GIVEN a VectorStoreRepository, chunker registry, embedder, and settings
    WHEN get_rag_ingest_service is invoked
    THEN a configured RagIngestService instance is returned.
    """
    repository = MagicMock(spec=VectorStoreRepository)
    embedder = MagicMock(spec=OpenAIEmbedder)
    settings = Settings(app_env=Environment.TEST)

    service = get_rag_ingest_service(
        repository=repository,
        chunker_registry={},
        embedder=embedder,
        settings=settings,
    )

    assert isinstance(service, RagIngestService)
