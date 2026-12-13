# src/aie_estimator/generation/rag/retriever.py
"""
Async semantic and hybrid retriever over PostgreSQL + ``pgvector``.

Embeds natural-language queries with ``OpenAIEmbedder.embed_one`` (matching the
``text-embedding-3-small`` space used at ingestion), dispatches to
``VectorStoreRepository.search_by_cosine_distance`` (``mode="vector"``) or
``VectorStoreRepository.search_hybrid`` (``mode="hybrid"``), filters out distant
matches (returning ``low_confidence=True`` when none qualify), and balances
results across budgets so one document does not dominate the response.
"""

# --- Python Standard Library ---
from collections import defaultdict, deque
import time
from typing import Final

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import (
    ChunkMatch,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.schemas.search import SearchFilters, SearchMode, SearchResponse, SearchResult
from aie_estimator.settings import (
    DEFAULT_HNSW_EF_SEARCH,
    DEFAULT_RETRIEVAL_DISTANCE_THRESHOLD,
    DEFAULT_RETRIEVAL_MAX_CHUNKS_PER_BUDGET,
    IterativeScanMode,
)

_DETAIL_EMBEDDER_UNAVAILABLE: Final[str] = "Embedding service is not available."


class RetrieverUnavailableError(Exception):
    """Raised when semantic retrieval is invoked without a configured embedder."""


def _select_diverse_matches(
    matches: list[ChunkMatch],
    *,
    k: int,
    max_chunks_per_budget: int,
) -> list[ChunkMatch]:
    """
    Pick up to ``k`` chunks while avoiding too many results from the same budget.

    First, take a maximum of `max_chunks_per_budget` chunks per document
    (retaining the highest-ranked ones) and set aside the remaining chunks for that document.
    If we still have fewer than ``k`` chunks, take turns picking one extra chunk
    from each document until we reach ``k`` or run out of chunks.

    :param matches: Ranked candidate chunks from the vector store.
    :param k: Maximum number of chunks to return.
    :param max_chunks_per_budget: Initial limit per document before using leftover chunks.

    :return: Up to ``k`` chunks balanced across documents.
    """
    selected: list[ChunkMatch] = []
    counts_by_doc: defaultdict[int, int] = defaultdict(int)
    overflow_by_doc: defaultdict[int, deque[ChunkMatch]] = defaultdict(deque)

    # Phase 1: respect the ranking with a cap per document.
    for match in matches:
        doc_id = match.document_id
        if counts_by_doc[doc_id] < max_chunks_per_budget:
            counts_by_doc[doc_id] += 1
            selected.append(match)
            if len(selected) == k:
                return selected
        else:
            overflow_by_doc[doc_id].append(match)

    # Phase 2: rotating shifts between the leftovers of each document.
    queues = deque(overflow_by_doc.values())
    while queues and len(selected) < k:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)

    return selected


def _match_rank_key(match: ChunkMatch, mode: SearchMode) -> tuple[float, ...]:
    """
    Build a deterministic ascending sort key so better matches always sort first.

    :param match: Candidate chunk returned by the vector store repository.
    :param mode: Active retrieval mode (``"vector"`` or ``"hybrid"``).

    :return: Comparable tuple ordered best-first for deduplication and global sorting.
    """
    distance = match.distance if match.distance is not None else float("inf")
    if mode == "hybrid":
        # Negate RRF score so higher-scoring fused hits sort ahead of lower scores.
        negated_score = -(match.score if match.score is not None else float("-inf"))
        return (negated_score, distance, float(match.id))
    return (distance, float(match.id))


def _build_search_response(
    *,
    query: str,
    k: int,
    mode: SearchMode,
    matches: list[ChunkMatch],
    started_at: float,
    embed_finished_at: float,
    finished_at: float,
) -> SearchResponse:
    """
    Project selected ``ChunkMatch`` rows and phase timings into a ``SearchResponse``.

    :param query: Executed query string (or joined multi-query summary).
    :param k: Requested result ceiling.
    :param mode: Executed retrieval strategy.
    :param matches: Selected ``ChunkMatch`` rows after per-budget chunk cap balancing.
    :param started_at: Monotonic timestamp before embedding started.
    :param embed_finished_at: Monotonic timestamp after embedding finished.
    :param finished_at: Monotonic timestamp after database lookups finished.

    :return: Populated ``SearchResponse`` envelope.
    """
    results = [
        SearchResult(
            chunk_id=match.id,
            document_id=match.document_id,
            chunk_type=match.chunk_type,
            content=match.content,
            distance=match.distance,
            score=match.score,
            metadata=match.metadata,
            source_path=match.source_path,
            document_metadata=match.document_metadata,
        )
        for match in matches
    ]
    return SearchResponse(
        query=query,
        k=k,
        mode=mode,
        search_time_ms=int((finished_at - started_at) * 1000),
        embedding_time_ms=int((embed_finished_at - started_at) * 1000),
        db_time_ms=int((finished_at - embed_finished_at) * 1000),
        low_confidence=len(results) == 0,
        results=results,
    )


class SemanticRetriever:
    """
    Orchestrates query embedding, vector/hybrid search, and retrieval discipline.

    Retrieval discipline enforces quality and diversity before chunks reach the LLM:
    1. Discard matches beyond ``distance_threshold``, returning ``low_confidence=True``
       when none qualify rather than returning weak noise.
    2. Apply structured metadata filters (``SearchFilters``).
    3. Cap chunks per budget (``max_chunks_per_budget``) and backfill leftover chunks
       in rotating turns so no single historical budget dominates the results.
    """

    def __init__(
        self,
        *,
        repository: VectorStoreRepository,
        embedder: OpenAIEmbedder | None,
        iterative_scan: IterativeScanMode = "strict_order",
        ef_search: int = DEFAULT_HNSW_EF_SEARCH,
        distance_threshold: float = DEFAULT_RETRIEVAL_DISTANCE_THRESHOLD,
        max_chunks_per_budget: int = DEFAULT_RETRIEVAL_MAX_CHUNKS_PER_BUDGET,
    ) -> None:
        """
        Initialize the retriever with persistence, embedding, and retrieval discipline settings.

        :param repository: PostgreSQL + pgvector repository for cosine-distance and hybrid queries.
        :param embedder: Async OpenAI embedder, or ``None`` when ``OPENAI_API_KEY`` is unset.
        :param iterative_scan: pgvector ``hnsw.iterative_scan`` mode forwarded for filtered searches.
        :param ef_search: pgvector ``hnsw.ef_search`` beam width forwarded to repository searches.
        :param distance_threshold: Default maximum cosine distance cutoff.
        :param max_chunks_per_budget: Default maximum chunks taken from one budget before using leftover chunks.
        """
        # Keep embedder optional so search_router still opens the rag.search span and returns HTTP 503.
        self._repository = repository
        self._embedder = embedder
        self.iterative_scan: Final[IterativeScanMode] = iterative_scan
        self.ef_search: Final[int] = ef_search
        self.distance_threshold: Final[float] = distance_threshold
        self.max_chunks_per_budget: Final[int] = max_chunks_per_budget

    def _resolve_search_params(
        self,
        *,
        k: int,
        distance_threshold: float | None,
        max_chunks_per_budget: int | None,
    ) -> tuple[float, int, int]:
        """
        Resolve effective distance threshold, per-budget chunk cap, and candidate pool limit.

        :param k: Requested maximum number of chunks to return.
        :param distance_threshold: Optional per-request cosine distance cutoff override.
        :param max_chunks_per_budget: Optional override for the maximum chunks taken from one budget before using leftovers.

        :return: Tuple of ``(effective_threshold, effective_cap, candidate_limit)``.
        """
        effective_threshold = self.distance_threshold if distance_threshold is None else distance_threshold
        effective_cap = self.max_chunks_per_budget if max_chunks_per_budget is None else max_chunks_per_budget
        # Fetch extra candidates (at least 20) so we still have enough chunks from other budgets
        # after limiting how many chunks come from a single budget.
        candidate_limit = max(k * 4, 20) if effective_cap < k else k
        return effective_threshold, effective_cap, candidate_limit

    async def _fetch_matches(
        self,
        *,
        query: str,
        query_vector: list[float],
        candidate_limit: int,
        mode: SearchMode,
        filters: SearchFilters | None,
        distance_threshold: float,
    ) -> list[ChunkMatch]:
        """
        Dispatch one embedded query to the vector or hybrid repository search method.

        :param query: Query string used for full-text search in hybrid mode.
        :param query_vector: Query embedding vector matching the stored chunk vector space.
        :param candidate_limit: Maximum candidate rows requested from the repository.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param filters: Optional metadata filters constraining candidate chunks.
        :param distance_threshold: Active maximum cosine distance cutoff.

        :return: Ranked ``ChunkMatch`` rows returned by the repository.
        """
        if mode == "hybrid":
            return await self._repository.search_hybrid(
                query,
                query_vector,
                k=candidate_limit,
                filters=filters,
                distance_threshold=distance_threshold,
                iterative_scan=self.iterative_scan,
                ef_search=self.ef_search,
            )
        return await self._repository.search_by_cosine_distance(
            query_vector,
            k=candidate_limit,
            filters=filters,
            distance_threshold=distance_threshold,
            iterative_scan=self.iterative_scan,
            ef_search=self.ef_search,
        )

    async def search(
        self,
        *,
        query: str,
        k: int,
        mode: SearchMode = "vector",
        filters: SearchFilters | None = None,
        distance_threshold: float | None = None,
        max_chunks_per_budget: int | None = None,
    ) -> SearchResponse:
        """
        Embed ``query`` and return up to ``k`` chunks balanced across budgets under the active threshold.

        :param query: Normalized natural-language search query.
        :param k: Maximum number of chunks to return.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param filters: Optional metadata filters constraining candidate chunks.
        :param distance_threshold: Optional per-request cosine distance cutoff override.
        :param max_chunks_per_budget: Optional override for the maximum chunks taken from one budget before using leftover chunks.

        :return: ``SearchResponse`` containing ranked ``SearchResult`` items and latency breakdown.
        :raises RetrieverUnavailableError: If the embedder is unconfigured.
        """
        if self._embedder is None:
            raise RetrieverUnavailableError(_DETAIL_EMBEDDER_UNAVAILABLE)

        effective_threshold, effective_cap, candidate_limit = self._resolve_search_params(
            k=k,
            distance_threshold=distance_threshold,
            max_chunks_per_budget=max_chunks_per_budget,
        )

        started_at = time.perf_counter()
        query_vector = await self._embedder.embed_one(query)
        embed_finished_at = time.perf_counter()
        matches = await self._fetch_matches(
            query=query,
            query_vector=query_vector,
            candidate_limit=candidate_limit,
            mode=mode,
            filters=filters,
            distance_threshold=effective_threshold,
        )
        finished_at = time.perf_counter()

        selected = _select_diverse_matches(matches, k=k, max_chunks_per_budget=effective_cap)
        return _build_search_response(
            query=query,
            k=k,
            mode=mode,
            matches=selected,
            started_at=started_at,
            embed_finished_at=embed_finished_at,
            finished_at=finished_at,
        )

    async def search_by_queries(
        self,
        queries: list[str],
        *,
        k: int,
        mode: SearchMode = "vector",
        filters: SearchFilters | None = None,
        distance_threshold: float | None = None,
        max_chunks_per_budget: int | None = None,
    ) -> SearchResponse:
        """
        Retrieve and merge chunks across one or more reformulated sub-queries.

        Delegates directly to ``search`` for single-query inputs. For multiple queries,
        batches embeddings in a single ``embed_many`` call, runs per-vector repository
        lookups, merges and deduplicates matches by ``chunk_id`` (keeping each chunk's
        best rank), and then applies ``max_chunks_per_budget`` once across the combined
        list so one historical budget cannot exceed the limit by matching multiple
        sub-queries.

        :param queries: Non-empty list of non-blank search queries.
        :param k: Maximum number of chunks to return.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param filters: Optional metadata filters constraining candidate chunks.
        :param distance_threshold: Optional per-request cosine distance cutoff override.
        :param max_chunks_per_budget: Optional override for the maximum chunks taken from one budget before using leftover chunks.

        :return: ``SearchResponse`` containing deduplicated ``SearchResult`` items balanced across budgets.
        :raises ValueError: If ``queries`` is empty or contains a blank string.
        :raises RetrieverUnavailableError: If the embedder is unconfigured.
        """
        if not queries or any(not query.strip() for query in queries):
            raise ValueError("queries must be a non-empty list of non-blank strings.")
        if self._embedder is None:
            raise RetrieverUnavailableError(_DETAIL_EMBEDDER_UNAVAILABLE)

        if len(queries) == 1:
            return await self.search(
                query=queries[0],
                k=k,
                mode=mode,
                filters=filters,
                distance_threshold=distance_threshold,
                max_chunks_per_budget=max_chunks_per_budget,
            )

        effective_threshold, effective_cap, candidate_limit = self._resolve_search_params(
            k=k,
            distance_threshold=distance_threshold,
            max_chunks_per_budget=max_chunks_per_budget,
        )

        started_at = time.perf_counter()
        query_vectors = await self._embedder.embed_many(queries)
        embed_finished_at = time.perf_counter()

        best_by_id: dict[int, tuple[tuple[float, ...], ChunkMatch]] = {}
        for query_text, query_vector in zip(queries, query_vectors, strict=True):
            matches = await self._fetch_matches(
                query=query_text,
                query_vector=query_vector,
                candidate_limit=candidate_limit,
                mode=mode,
                filters=filters,
                distance_threshold=effective_threshold,
            )
            for match in matches:
                rank_key = _match_rank_key(match, mode)
                existing = best_by_id.get(match.id)
                if existing is None or rank_key < existing[0]:
                    best_by_id[match.id] = (rank_key, match)
        finished_at = time.perf_counter()

        ranked_matches = [match for _, match in sorted(best_by_id.values(), key=lambda entry: entry[0])]
        selected = _select_diverse_matches(ranked_matches, k=k, max_chunks_per_budget=effective_cap)
        return _build_search_response(
            query=" | ".join(queries),
            k=k,
            mode=mode,
            matches=selected,
            started_at=started_at,
            embed_finished_at=embed_finished_at,
            finished_at=finished_at,
        )
