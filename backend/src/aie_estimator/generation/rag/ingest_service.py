# src/aie_estimator/generation/rag/ingest_service.py
"""
Transactional RAG document ingestion orchestration.

Coordinates duplicate pre-checks, strategy-based chunking, batch embedding, and
atomic PostgreSQL + ``pgvector`` persistence via ``VectorStoreRepository``.
Chunking and embedding execute outside any database transaction so connection
pool slots are never held across external HTTP calls or rate-limit retries.
"""

# --- Python Standard Library ---
from dataclasses import dataclass
import time
from typing import Any, Final

# --- App modules ---
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.foundation.persistence.repositories.vector_store import (
    ChunkInsert,
    DuplicateDocumentError,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.chunking.helpers import (
    build_chunk_metadata,
    derive_chunk_type,
)
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.schemas.embeddings import (
    ChunkingStrategy,
    EmbeddingIngestRequest,
    EmbeddingIngestResponse,
)

_DETAIL_EMBEDDER_UNAVAILABLE: Final[str] = "Embedding service is not available."
_DETAIL_CHUNKER_UNAVAILABLE: Final[str] = "Requested chunking strategy is not available."


class IngestServiceUnavailableError(Exception):
    """Raised when a required embedding or chunking dependency is unconfigured."""

    def __init__(self, *, reason: str, detail: str) -> None:
        """
        Initialize the unavailability error with machine-readable reason and client detail.

        :param reason: Stable machine-readable reason token for structured logs.
        :param detail: Sanitized client-facing error message.
        """
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Internal ingestion output pairing the HTTP response with telemetry metrics."""

    response: EmbeddingIngestResponse
    total_tokens: int
    estimated_cost_usd: float


class RagIngestService:
    """Orchestrates single-document duplicate checking, chunking, embedding, and atomic storage."""

    def __init__(
        self,
        *,
        repository: VectorStoreRepository,
        chunker_registry: dict[ChunkingStrategy, Chunker | None],
        embedder: OpenAIEmbedder | None,
        embedding_model: str,
    ) -> None:
        """
        Initialize the ingest service with persistence, chunking, and embedding collaborators.

        :param repository: Atomic PostgreSQL + pgvector repository.
        :param chunker_registry: Strategy-keyed mapping of configured chunkers.
        :param embedder: Async OpenAI embedder, or ``None`` when ``OPENAI_API_KEY`` is unset.
        :param embedding_model: Configured embedding model name used for cost estimation.
        """
        self._repository = repository
        self._chunker_registry = chunker_registry
        self._embedder = embedder
        self._embedding_model = embedding_model

    async def ingest(self, request: EmbeddingIngestRequest) -> IngestResult:
        """
        Chunk, embed, and atomically persist a single historical budget document.

        :param request: Validated single-document ingest request.

        :return: ``IngestResult`` containing ``EmbeddingIngestResponse`` and token/cost telemetry.
        :raises IngestServiceUnavailableError: If the embedder or requested chunker is unconfigured.
        :raises DuplicateDocumentError: If ``request.source_path`` already exists in ``public.documents``.
        """
        started_at = time.perf_counter()

        # Check service availability before hitting the database or external APIs.
        if self._embedder is None:
            raise IngestServiceUnavailableError(
                reason="embedder_unavailable",
                detail=_DETAIL_EMBEDDER_UNAVAILABLE,
            )

        chunker = self._chunker_registry.get(request.strategy)
        if chunker is None:
            raise IngestServiceUnavailableError(
                reason="chunker_unavailable",
                detail=_DETAIL_CHUNKER_UNAVAILABLE,
            )

        # Pre-check outside any transaction to avoid embedding/LLM spend on known duplicates; concurrent races still hit ON CONFLICT in persist_document_with_chunks.
        existing_id = await self._repository.find_document_id(request.source_path)
        if existing_id is not None:
            raise DuplicateDocumentError(source_path=request.source_path, document_id=existing_id)

        # Chunk and embed outside DB transactions so pool connections are never held across HTTP retries.
        budget = request.content
        chunking_result = await chunker.chunk([budget])
        chunks = chunking_result.chunks
        vectors = await self._embedder.embed_many([chunk.text for chunk in chunks])

        chunk_inserts = [
            ChunkInsert(
                chunk_type=derive_chunk_type(chunk, request.strategy),
                content=chunk.text,
                metadata=build_chunk_metadata(chunk, request.strategy),
                embedding=vector,
            )
            # strict=True: embed_many must return exactly one vector per chunk, in order.
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        # Omit client_metadata.name to preserve PII hygiene in persisted document metadata.
        doc_metadata: dict[str, Any] = {
            "budget_id": budget.budget_id,
            "client_sector": budget.client_metadata.sector,
            "country": budget.client_metadata.country,
            "main_technology": budget.main_technology,
            "year": budget.year,
            "total_estimated_hours": budget.total_estimated_hours,
            "strategy": request.strategy,
        }

        document_id = await self._repository.persist_document_with_chunks(
            source_path=request.source_path,
            document_type=request.document_type,
            doc_metadata=doc_metadata,
            chunks=chunk_inserts,
        )

        # Local tiktoken count: embed_many returns vectors only, so this can differ slightly from billed tokens.
        total_tokens = sum(chunk.token_count for chunk in chunks)
        embedding_cost_usd = estimate_cost(self._embedding_model, total_tokens, 0) or 0.0
        estimated_cost_usd = embedding_cost_usd + chunking_result.extra_cost_usd
        # Guard against empty chunker output so vectors[0] never raises IndexError.
        embedding_dimension = len(vectors[0]) if vectors else 0
        ingestion_time_ms = int((time.perf_counter() - started_at) * 1000)

        return IngestResult(
            response=EmbeddingIngestResponse(
                document_id=document_id,
                chunks_created=len(chunk_inserts),
                embedding_dimension=embedding_dimension,
                ingestion_time_ms=ingestion_time_ms,
            ),
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )
