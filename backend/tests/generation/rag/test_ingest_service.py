# tests/generation/rag/test_ingest_service.py
"""Unit tests for ``RagIngestService`` orchestration, duplicate pre-checks, and PII hygiene."""

# --- Python Standard Library ---
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.foundation.persistence.repositories.vector_store import (
    ChunkInsert,
    DuplicateDocumentError,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker
from aie_estimator.generation.rag.ingest_service import (
    IngestServiceUnavailableError,
    RagIngestService,
)
from aie_estimator.schemas.embeddings import Chunk, ChunkingResult, EmbeddingIngestRequest, HistoricalBudget

_SOURCE_PATH: Final[str] = "data/budgets/budget_2024_q1_fintech.json"


def _make_request(*, strategy: str = "structural") -> EmbeddingIngestRequest:
    """Build a valid single-document ``EmbeddingIngestRequest`` for unit tests."""
    budget = HistoricalBudget.model_validate(
        {
            "budget_id": "BUD-2024-001",
            "client_metadata": {"name": "Secret Client Corp", "sector": "finance", "country": "ES"},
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
    )
    return EmbeddingIngestRequest(
        source_path=_SOURCE_PATH,
        document_type="historical_budget",
        content=budget,
        strategy=strategy,  # type: ignore[arg-type]
    )


@pytest.mark.anyio
async def test_ingest_persists_document_and_chunks_without_client_name() -> None:
    """
    GIVEN a new source_path, structural chunker, mocked embedder, and mocked repository
    WHEN RagIngestService.ingest is awaited
    THEN it pre-checks, chunks, embeds, persists ChunkInserts without client_metadata.name, and returns IngestResult.
    """
    repo = MagicMock(spec=VectorStoreRepository)
    repo.find_document_id = AsyncMock(return_value=None)
    repo.persist_document_with_chunks = AsyncMock(return_value=42)

    embedder = MagicMock()
    v1 = [0.1] * 1536
    v2 = [0.2] * 1536
    embedder.embed_many = AsyncMock(return_value=[v1, v2])

    service = RagIngestService(
        repository=repo,
        chunker_registry={"structural": JSONStructuralChunker()},
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    result = await service.ingest(_make_request())

    assert result.response.document_id == 42
    assert result.response.chunks_created == 2
    assert result.response.embedding_dimension == 1536
    assert result.response.ingestion_time_ms >= 0
    assert result.total_tokens > 0
    assert result.estimated_cost_usd == estimate_cost("text-embedding-3-small", result.total_tokens, 0)

    repo.find_document_id.assert_awaited_once_with(_SOURCE_PATH)
    repo.persist_document_with_chunks.assert_awaited_once()
    call_kwargs = repo.persist_document_with_chunks.await_args.kwargs
    assert call_kwargs["source_path"] == _SOURCE_PATH
    assert call_kwargs["document_type"] == "historical_budget"
    assert call_kwargs["doc_metadata"] == {
        "budget_id": "BUD-2024-001",
        "client_sector": "finance",
        "country": "ES",
        "main_technology": "Python",
        "year": 2024,
        "total_estimated_hours": 80,
        "strategy": "structural",
    }
    assert "Secret Client Corp" not in str(call_kwargs["doc_metadata"])
    chunks: list[ChunkInsert] = call_kwargs["chunks"]
    assert len(chunks) == 2
    assert all(chunk.chunk_type == "budget_component" for chunk in chunks)
    assert chunks[0].metadata["chunk_id"] == "BUD-2024-001::AUTH-001"
    assert chunks[0].metadata["strategy"] == "structural"


@pytest.mark.anyio
async def test_ingest_precheck_duplicate_skips_chunking_and_embedding() -> None:
    """
    GIVEN a source_path that already exists in public.documents
    WHEN RagIngestService.ingest is awaited
    THEN DuplicateDocumentError is raised immediately without calling chunker, embedder, or persist.
    """
    repo = MagicMock(spec=VectorStoreRepository)
    repo.find_document_id = AsyncMock(return_value=99)
    repo.persist_document_with_chunks = AsyncMock()
    chunker = MagicMock()
    chunker.chunk = AsyncMock()
    embedder = MagicMock()
    embedder.embed_many = AsyncMock()

    service = RagIngestService(
        repository=repo,
        chunker_registry={"structural": chunker},
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    with pytest.raises(DuplicateDocumentError) as exc_info:
        await service.ingest(_make_request())

    assert exc_info.value.document_id == 99
    chunker.chunk.assert_not_called()
    embedder.embed_many.assert_not_called()
    repo.persist_document_with_chunks.assert_not_called()


@pytest.mark.anyio
async def test_ingest_embedder_failure_never_calls_persist() -> None:
    """
    GIVEN an embedder raising RuntimeError during embed_many
    WHEN RagIngestService.ingest is awaited
    THEN the error propagates and persist_document_with_chunks is never called.
    """
    repo = MagicMock(spec=VectorStoreRepository)
    repo.find_document_id = AsyncMock(return_value=None)
    repo.persist_document_with_chunks = AsyncMock()
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(side_effect=RuntimeError("boom"))

    service = RagIngestService(
        repository=repo,
        chunker_registry={"structural": JSONStructuralChunker()},
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    with pytest.raises(RuntimeError, match="boom"):
        await service.ingest(_make_request())

    repo.persist_document_with_chunks.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("embedder", "chunker_registry", "expected_reason"),
    [
        (None, {"structural": JSONStructuralChunker()}, "embedder_unavailable"),
        (MagicMock(), {"structural": None}, "chunker_unavailable"),
    ],
    ids=["missing_embedder", "missing_chunker"],
)
async def test_ingest_unavailable_dependency_raises_service_unavailable(
    embedder: Any,
    chunker_registry: dict[Any, Any],
    expected_reason: str,
) -> None:
    """
    GIVEN an unconfigured embedder or chunker strategy
    WHEN RagIngestService.ingest is awaited
    THEN IngestServiceUnavailableError is raised with the expected reason without touching the DB.
    """
    repo = MagicMock(spec=VectorStoreRepository)
    repo.find_document_id = AsyncMock()
    service = RagIngestService(
        repository=repo,
        chunker_registry=chunker_registry,
        embedder=embedder,
        embedding_model="text-embedding-3-small",
    )

    with pytest.raises(IngestServiceUnavailableError) as exc_info:
        await service.ingest(_make_request())

    assert exc_info.value.reason == expected_reason
    repo.find_document_id.assert_not_called()


@pytest.mark.anyio
async def test_ingest_adds_chunking_extra_cost_for_unpriced_model() -> None:
    """
    GIVEN an unpriced embedding model and a chunker reporting extra_cost_usd
    WHEN RagIngestService.ingest is awaited
    THEN estimated_cost_usd includes ChunkingResult.extra_cost_usd.
    """
    chunker = MagicMock()
    chunker.chunk = AsyncMock(
        return_value=ChunkingResult(
            chunks=[Chunk(chunk_id="BUD-2024-001::AUTH-001", text="stub", metadata={}, token_count=3)],
            extra_api_calls=1,
            extra_cost_usd=0.05,
            latency_ms=1.0,
        )
    )
    repo = MagicMock(spec=VectorStoreRepository)
    repo.find_document_id = AsyncMock(return_value=None)
    repo.persist_document_with_chunks = AsyncMock(return_value=7)
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=[[0.1] * 1536])

    service = RagIngestService(
        repository=repo,
        chunker_registry={"structural": chunker},
        embedder=embedder,
        embedding_model="unpriced-model",
    )

    result = await service.ingest(_make_request())

    assert result.estimated_cost_usd == pytest.approx(0.05)
