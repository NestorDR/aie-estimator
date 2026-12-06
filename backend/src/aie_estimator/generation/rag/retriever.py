# src/aie_estimator/generation/rag/retriever.py
"""
Async semantic and hybrid retriever over PostgreSQL + ``pgvector``.

Embeds natural-language queries with ``OpenAIEmbedder.embed_one`` (matching the
``text-embedding-3-small`` space used at ingestion) and dispatches to
``VectorStoreRepository.search_by_cosine_distance`` (``mode="vector"``) or
``VectorStoreRepository.search_hybrid`` (``mode="hybrid"``).
"""

# --- Python Standard Library ---
import time
from typing import Final

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.schemas.search import SearchFilters, SearchMode, SearchResponse, SearchResult
from aie_estimator.settings import DEFAULT_HNSW_EF_SEARCH, IterativeScanMode

_DETAIL_EMBEDDER_UNAVAILABLE: Final[str] = "Embedding service is not available."


class RetrieverUnavailableError(Exception):
    """Raised when semantic retrieval is invoked without a configured embedder."""


class SemanticRetriever:
    """Orchestrates query embedding and cosine-distance chunk retrieval."""

    def __init__(
        self,
        *,
        repository: VectorStoreRepository,
        embedder: OpenAIEmbedder | None,
        iterative_scan: IterativeScanMode = "strict_order",
        ef_search: int = DEFAULT_HNSW_EF_SEARCH,
    ) -> None:
        """
        Initialize the retriever with persistence and embedding collaborators.

        :param repository: PostgreSQL + pgvector repository for cosine-distance queries.
        :param embedder: Async OpenAI embedder, or ``None`` when ``OPENAI_API_KEY`` is unset.
        :param iterative_scan: pgvector ``hnsw.iterative_scan`` mode forwarded for filtered searches.
        :param ef_search: pgvector ``hnsw.ef_search`` beam width forwarded to repository searches.
        """
        # Keep embedder optional so search_router still opens the rag.search span and returns HTTP 503.
        self._repository = repository
        self._embedder = embedder
        self.iterative_scan: Final[IterativeScanMode] = iterative_scan
        self.ef_search: Final[int] = ef_search

    async def search(
        self,
        *,
        query: str,
        k: int,
        mode: SearchMode = "vector",
        filters: SearchFilters | None = None,
    ) -> SearchResponse:
        """
        Embed ``query`` and return top-``k`` chunks via vector cosine distance or hybrid RRF fusion.

        :param query: Normalized natural-language search query.
        :param k: Maximum number of chunks to return.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param filters: Optional metadata filters constraining candidate chunks.

        :return: ``SearchResponse`` containing ranked ``SearchResult`` items and elapsed latency.
        :raises RetrieverUnavailableError: If the embedder is unconfigured.
        """
        if self._embedder is None:
            raise RetrieverUnavailableError(_DETAIL_EMBEDDER_UNAVAILABLE)

        started_at = time.perf_counter()
        query_vector = await self._embedder.embed_one(query)
        if mode == "hybrid":
            matches = await self._repository.search_hybrid(
                query,
                query_vector,
                k=k,
                filters=filters,
                iterative_scan=self.iterative_scan,
                ef_search=self.ef_search,
            )
        else:
            matches = await self._repository.search_by_cosine_distance(
                query_vector,
                k=k,
                filters=filters,
                iterative_scan=self.iterative_scan,
                ef_search=self.ef_search,
            )
        search_time_ms = int((time.perf_counter() - started_at) * 1000)

        results = [
            SearchResult(
                chunk_id=match.id,
                document_id=match.document_id,
                chunk_type=match.chunk_type,
                content=match.content,
                distance=match.distance,
                score=match.score,
                metadata=match.metadata,
            )
            for match in matches
        ]
        return SearchResponse(
            query=query,
            k=k,
            mode=mode,
            search_time_ms=search_time_ms,
            results=results,
        )
