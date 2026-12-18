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
import asyncio
from collections import defaultdict, deque
import time
from typing import Final

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import (
    ChunkMatch,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.fusion import reciprocal_rank_fusion, round_robin_merge
from aie_estimator.generation.rag.reranker import Reranker
from aie_estimator.schemas.search import (
    FusionStrategy,
    SearchFilters,
    SearchMode,
    SearchResponse,
    SearchResult,
)
from aie_estimator.settings import (
    DEFAULT_HNSW_EF_SEARCH,
    DEFAULT_RETRIEVAL_DISTANCE_THRESHOLD,
    DEFAULT_RETRIEVAL_MAX_CHUNKS_PER_BUDGET,
    DEFAULT_RETRIEVAL_RECALL_TOP_K,
    DEFAULT_RETRIEVAL_RRF_K,
    IterativeScanMode,
)

_DETAIL_EMBEDDER_UNAVAILABLE: Final[str] = "Embedding service is not available."
_DETAIL_RERANKER_UNAVAILABLE: Final[str] = "Reranker service is not available."


class RetrieverUnavailableError(Exception):
    """Raised when semantic retrieval or requested reranking is invoked without its required dependency."""

    def __init__(self, message: str, *, reason: str = "embedder_unavailable") -> None:
        """
        Initialize the unavailability error with a sanitized detail message and telemetry reason code.

        :param message: User-safe detail message surfaced on HTTP 503 responses.
        :param reason: Structured telemetry reason identifier.
        """
        self.reason: Final[str] = reason
        super().__init__(message)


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


def _fuse_matches(
    per_query_matches: list[list[ChunkMatch]],
    *,
    fusion: FusionStrategy,
    mode: SearchMode,
    rrf_k: int,
) -> list[ChunkMatch]:
    """
    Fuse per-subquery ``ChunkMatch`` lists via RRF consensus or round-robin interleaving.

    :param per_query_matches: Ranked ``ChunkMatch`` lists returned for each sub-query.
    :param fusion: Fusion strategy (``"rrf"`` for consensus or ``"round_robin"`` for coverage).
    :param mode: Active retrieval mode (``"vector"`` or ``"hybrid"``) for metadata tie-breaking.
    :param rrf_k: Positive RRF smoothing constant.

    :return: Fused and deduplicated list of ``ChunkMatch`` rows.
    """
    if fusion == "round_robin":
        return round_robin_merge(per_query_matches, key=lambda match: match.id)

    # Use 0-based RRF solely to order IDs across variants; keep each chunk's best-ranked ChunkMatch unchanged
    # so PostgreSQL's ChunkMatch.score stays None in vector mode and preserves SQL hybrid RRF scores in hybrid mode.
    best_by_id: dict[int, tuple[tuple[float, ...], ChunkMatch]] = {}
    rankings: list[list[int]] = []
    for matches in per_query_matches:
        rankings.append([match.id for match in matches])
        for match in matches:
            rank_key = _match_rank_key(match, mode)
            existing = best_by_id.get(match.id)
            if existing is None or rank_key < existing[0]:
                best_by_id[match.id] = (rank_key, match)

    fused_ids = reciprocal_rank_fusion(rankings, k=rrf_k)
    return [best_by_id[chunk_id][1] for chunk_id in fused_ids]


def _build_search_response(
    *,
    query: str,
    k: int,
    mode: SearchMode,
    matches: list[ChunkMatch],
    started_at: float,
    embed_finished_at: float,
    db_finished_at: float,
    finished_at: float,
    reranked: bool = False,
    rerank_scores_by_id: dict[int, float] | None = None,
) -> SearchResponse:
    """
    Project selected ``ChunkMatch`` rows and phase timings into a ``SearchResponse``.

    :param query: Executed query string (or joined multi-query summary).
    :param k: Requested result ceiling.
    :param mode: Executed retrieval strategy.
    :param matches: Selected ``ChunkMatch`` rows after per-budget chunk cap balancing.
    :param started_at: Monotonic timestamp before embedding started.
    :param embed_finished_at: Monotonic timestamp after embedding finished.
    :param db_finished_at: Monotonic timestamp after database lookups finished (excludes reranking).
    :param finished_at: Monotonic timestamp after retrieval and optional reranking finished.
    :param reranked: Whether cross-encoder reranking scored the candidate pool.
    :param rerank_scores_by_id: Optional mapping from ``chunk_id`` to cross-encoder relevance score.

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
            rerank_score=rerank_scores_by_id.get(match.id) if rerank_scores_by_id is not None else None,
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
        # Measure database lookup separately from cross-encoder scoring so callers can attribute latency per stage.
        db_time_ms=int((db_finished_at - embed_finished_at) * 1000),
        reranked=reranked,
        rerank_time_ms=int((finished_at - db_finished_at) * 1000) if reranked else 0,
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
        reranker: Reranker | None = None,
        reranker_enabled: bool = False,
        recall_top_k: int = DEFAULT_RETRIEVAL_RECALL_TOP_K,
        rrf_k: int = DEFAULT_RETRIEVAL_RRF_K,
        iterative_scan: IterativeScanMode = "strict_order",
        ef_search: int = DEFAULT_HNSW_EF_SEARCH,
        distance_threshold: float = DEFAULT_RETRIEVAL_DISTANCE_THRESHOLD,
        max_chunks_per_budget: int = DEFAULT_RETRIEVAL_MAX_CHUNKS_PER_BUDGET,
    ) -> None:
        """
        Initialize the retriever with persistence, embedding, reranking, and retrieval discipline settings.

        :param repository: PostgreSQL + pgvector repository for cosine-distance and hybrid queries.
        :param embedder: Async OpenAI embedder, or ``None`` when ``OPENAI_API_KEY`` is unset.
        :param reranker: Optional cross-encoder reranker used when reranking is active.
        :param reranker_enabled: Default server-wide toggle when per-request ``rerank`` is ``None``.
        :param recall_top_k: Minimum candidate pool recalled before cross-encoder reranking.
        :param rrf_k: Smoothing constant forwarded to ``VectorStoreRepository.search_hybrid``.
        :param iterative_scan: pgvector ``hnsw.iterative_scan`` mode forwarded for filtered searches.
        :param ef_search: pgvector ``hnsw.ef_search`` beam width forwarded to repository searches.
        :param distance_threshold: Default maximum cosine distance cutoff.
        :param max_chunks_per_budget: Default maximum chunks taken from one budget before using leftover chunks.
        """
        # Keep embedder optional so search_router still opens the rag.search span and returns HTTP 503.
        self._repository = repository
        self._embedder = embedder
        self._reranker = reranker
        self.reranker_enabled: Final[bool] = reranker_enabled
        self.recall_top_k: Final[int] = recall_top_k
        self.rrf_k: Final[int] = rrf_k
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
        rerank: bool | None,
    ) -> tuple[float, int, int, bool]:
        """
        Resolve effective threshold, per-budget cap, candidate pool limit, and rerank flag.

        :param k: Requested maximum number of chunks to return.
        :param distance_threshold: Optional per-request cosine distance cutoff override.
        :param max_chunks_per_budget: Optional override for the maximum chunks taken from one budget before using leftovers.
        :param rerank: Optional per-request reranking toggle (``None`` inherits ``self.reranker_enabled``).

        :return: Tuple of ``(effective_threshold, effective_cap, candidate_limit, effective_rerank)``.
        """
        effective_threshold = self.distance_threshold if distance_threshold is None else distance_threshold
        effective_cap = self.max_chunks_per_budget if max_chunks_per_budget is None else max_chunks_per_budget
        effective_rerank = self.reranker_enabled if rerank is None else rerank
        if effective_rerank:
            # Retrieval followed by re-ranking: with k=5 and recall_top_k=50, 50 preliminary candidates are obtained efficiently,
            # allowing the cross-encoder to promote relevant fragments that were not included in the initial top 5 results.
            candidate_limit = max(self.recall_top_k, k * 4, 20)
        else:
            # Fetch extra candidates (at least 20) so we still have enough chunks from other budgets
            # after limiting how many chunks come from a single budget.
            candidate_limit = max(k * 4, 20) if effective_cap < k else k
        return effective_threshold, effective_cap, candidate_limit, effective_rerank

    async def _rerank_matches(
        self,
        *,
        query: str,
        matches: list[ChunkMatch],
        reranker: Reranker,
    ) -> tuple[list[ChunkMatch], dict[int, float]]:
        """
        Score ``matches`` with the cross-encoder on a worker thread and sort descending.

        :param query: Query string paired with each candidate chunk's content.
        :param matches: Non-empty candidate chunks recalled from PostgreSQL.
        :param reranker: Configured ``Reranker`` instance.

        :return: Tuple of ``(ordered_matches, rerank_scores_by_id)``.
        :raises RuntimeError: If the reranker returns a score count that does not match ``matches``.
        """
        # Offload synchronous PyTorch/CrossEncoder inference so the FastAPI event loop stays responsive.
        scores = await asyncio.to_thread(
            reranker.score,
            query,
            [match.content for match in matches],
        )
        if len(scores) != len(matches):
            raise RuntimeError(
                f"Reranker returned {len(scores)} scores for {len(matches)} candidate chunks."
            )
        # Negate each cross-encoder relevance score so higher scores sort first; Timsort preserves recall order on ties.
        scored_pairs = sorted(zip(matches, scores, strict=True), key=lambda pair: -pair[1])
        ordered_matches = [match for match, _ in scored_pairs]
        rerank_scores_by_id = {match.id: score for match, score in scored_pairs}
        return ordered_matches, rerank_scores_by_id

    async def _finalize_search_response(
        self,
        *,
        query: str,
        k: int,
        mode: SearchMode,
        matches: list[ChunkMatch],
        effective_cap: int,
        reranker: Reranker | None,
        started_at: float,
        embed_finished_at: float,
        db_finished_at: float,
        max_rerank_candidates: int | None = None,
    ) -> SearchResponse:
        """
        Optionally rerank recalled candidates, apply per-budget diversity, and build ``SearchResponse``.

        :param query: Query string (or joined multi-query string) used for scoring and response metadata.
        :param k: Requested maximum number of results.
        :param mode: Active retrieval mode (``"vector"`` or ``"hybrid"``).
        :param matches: Recalled candidate chunks ordered by initial retrieval rank.
        :param effective_cap: Active per-budget soft cap for diversity selection.
        :param reranker: Active ``Reranker`` instance when reranking is enabled, or ``None`` to skip reranking.
        :param started_at: Monotonic timestamp before embedding started.
        :param embed_finished_at: Monotonic timestamp after embedding finished.
        :param db_finished_at: Monotonic timestamp after database lookups finished.
        :param max_rerank_candidates: Optional ceiling applied to the candidate pool before reranking.

        :return: Finalized ``SearchResponse`` with diversity-capped results and stage timings.
        """
        # Short-circuit on 0 hits before reranking; otherwise rescore before per-budget diversity selection
        # so the top chunks per budget reflect cross-encoder relevance rather than coarse recall order.
        if reranker is not None and matches:
            candidates = matches[:max_rerank_candidates] if max_rerank_candidates is not None else matches
            ordered_matches, rerank_scores_by_id = await self._rerank_matches(
                query=query,
                matches=candidates,
                reranker=reranker,
            )
            reranked = True
            finished_at = time.perf_counter()
        else:
            ordered_matches, rerank_scores_by_id, reranked = matches, {}, False
            finished_at = db_finished_at

        selected = _select_diverse_matches(ordered_matches, k=k, max_chunks_per_budget=effective_cap)
        return _build_search_response(
            query=query,
            k=k,
            mode=mode,
            matches=selected,
            started_at=started_at,
            embed_finished_at=embed_finished_at,
            db_finished_at=db_finished_at,
            finished_at=finished_at,
            reranked=reranked,
            rerank_scores_by_id=rerank_scores_by_id,
        )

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
                rrf_k=self.rrf_k,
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
        rerank: bool | None = None,
    ) -> SearchResponse:
        """
        Embed ``query`` and return up to ``k`` chunks balanced across budgets under the active threshold.

        :param query: Normalized natural-language search query.
        :param k: Maximum number of chunks to return.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param filters: Optional metadata filters constraining candidate chunks.
        :param distance_threshold: Optional per-request cosine distance cutoff override.
        :param max_chunks_per_budget: Optional override for the maximum chunks taken from one budget before using leftover chunks.
        :param rerank: Optional per-request reranking toggle overriding ``self.reranker_enabled``.

        :return: ``SearchResponse`` containing ranked ``SearchResult`` items and latency breakdown.
        :raises RetrieverUnavailableError: If the embedder is unconfigured or reranking is requested without a reranker.
        """
        if self._embedder is None:
            raise RetrieverUnavailableError(_DETAIL_EMBEDDER_UNAVAILABLE)

        effective_threshold, effective_cap, candidate_limit, effective_rerank = self._resolve_search_params(
            k=k,
            distance_threshold=distance_threshold,
            max_chunks_per_budget=max_chunks_per_budget,
            rerank=rerank,
        )
        active_reranker = self._reranker if effective_rerank else None
        # Fail fast before calling OpenAI embeddings or PostgreSQL when reranking is requested without a reranker.
        if effective_rerank and active_reranker is None:
            raise RetrieverUnavailableError(_DETAIL_RERANKER_UNAVAILABLE, reason="reranker_unavailable")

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
        db_finished_at = time.perf_counter()

        return await self._finalize_search_response(
            query=query,
            k=k,
            mode=mode,
            matches=matches,
            effective_cap=effective_cap,
            reranker=active_reranker,
            started_at=started_at,
            embed_finished_at=embed_finished_at,
            db_finished_at=db_finished_at,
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
        rerank: bool | None = None,
        fusion: FusionStrategy = "round_robin",
        rerank_query: str | None = None,
    ) -> SearchResponse:
        """
        Retrieve and fuse chunks across one or more reformulated or transformed sub-queries.

        Delegates directly to ``search`` for single-query inputs. For multiple queries,
        batches embeddings in a single ``embed_many`` call, runs per-vector repository
        lookups concurrently via ``asyncio.gather``, fuses per-query lists by ``fusion``
        (``"round_robin"`` for topic coverage or ``"rrf"`` for consensus), optionally
        reranks up to ``recall_top_k`` pooled candidates against ``rerank_query`` (or
        ``" | ".join(queries)`` when omitted), and caps per-budget results across the
        combined list.

        :param queries: Non-empty list of non-blank search queries.
        :param k: Maximum number of chunks to return.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param filters: Optional metadata filters constraining candidate chunks.
        :param distance_threshold: Optional per-request cosine distance cutoff override.
        :param max_chunks_per_budget: Optional override for the maximum chunks taken from one budget before using leftover chunks.
        :param rerank: Optional per-request reranking toggle overriding ``self.reranker_enabled``.
        :param fusion: Multi-query fusion mode (``"round_robin"`` or ``"rrf"``).
        :param rerank_query: Optional original caller query used for cross-encoder scoring and response metadata.

        :return: ``SearchResponse`` containing fused ``SearchResult`` items balanced across budgets.
        :raises ValueError: If ``queries`` is empty or contains a blank string.
        :raises RetrieverUnavailableError: If the embedder is unconfigured or reranking is requested without a reranker.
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
                rerank=rerank,
            )

        effective_threshold, effective_cap, candidate_limit, effective_rerank = self._resolve_search_params(
            k=k,
            distance_threshold=distance_threshold,
            max_chunks_per_budget=max_chunks_per_budget,
            rerank=rerank,
        )
        active_reranker = self._reranker if effective_rerank else None
        # Fail fast before calling OpenAI embeddings or PostgreSQL when reranking is requested without a reranker.
        if effective_rerank and active_reranker is None:
            raise RetrieverUnavailableError(_DETAIL_RERANKER_UNAVAILABLE, reason="reranker_unavailable")

        started_at = time.perf_counter()
        query_vectors = await self._embedder.embed_many(queries)
        embed_finished_at = time.perf_counter()

        per_query_matches = list(
            await asyncio.gather(
                *(
                    self._fetch_matches(
                        query=query_text,
                        query_vector=query_vector,
                        candidate_limit=candidate_limit,
                        mode=mode,
                        filters=filters,
                        distance_threshold=effective_threshold,
                    )
                    for query_text, query_vector in zip(queries, query_vectors, strict=True)
                )
            )
        )
        db_finished_at = time.perf_counter()

        fused_matches = _fuse_matches(
            per_query_matches,
            fusion=fusion,
            mode=mode,
            rrf_k=self.rrf_k,
        )
        # Score cross-encoder reranking against the caller's original query when provided so pipe-joined variants
        # or repeated terms do not skew relevance scoring; keep " | ".join(queries) for callers like RagEstimator.
        resolved_query = rerank_query.strip() if rerank_query and rerank_query.strip() else " | ".join(queries)
        # Cap the fused multi-query pool to recall_top_k so one cross-encoder pass stays bounded.
        return await self._finalize_search_response(
            query=resolved_query,
            k=k,
            mode=mode,
            matches=fused_matches,
            effective_cap=effective_cap,
            reranker=active_reranker,
            started_at=started_at,
            embed_finished_at=embed_finished_at,
            db_finished_at=db_finished_at,
            max_rerank_candidates=self.recall_top_k,
        )
