# src/aie_estimator/generation/rag/analysis/comparison.py
"""
In-memory async comparison framework for RAG chunking strategies.

Computes corpus health statistics (token distribution, orphan/obese counts,
auxiliary and embedding USD cost, latency) and memoized top-k cosine similarity
retrieval across registered ``Chunker`` strategies, while gracefully skipping
``None`` entries when provider credentials are unset. Also provides standalone
threshold calibration for ``TopicSegmentationChunker`` on transcripts.
"""

# --- Python Standard Library ---
from collections.abc import Mapping, Sequence
from typing import Final

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field
import structlog

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import (
    Chunk,
    ChunkingResult,
    HistoricalBudget,
    TranscriptDocument,
)
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.generation.rag.analysis.similarity import cosine_similarity, percentile
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.chunking.transcript import TopicSegmentationChunker
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.settings import get_settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

# Degeneracy thresholds (tokens) aligned with Session 7 evaluation guidelines.
ORPHAN_MAX_TOKENS: Final[int] = 20
OBESE_MIN_TOKENS: Final[int] = 800
_PREVIEW_LIMIT: Final[int] = 160

DEFAULT_COMPARISON_QUERIES: Final[tuple[str, ...]] = (
    "OAuth 2.0 authentication backend with JWT tokens for fintech mobile app",
    "E-commerce product catalog search, inventory sync, and checkout workflow",
    "GDPR data privacy compliance, audit logging, and PII pseudonymization",
    "Autenticacion OAuth y cumplimiento PSD2 para banca movil",
)
DEFAULT_TRANSCRIPT_THRESHOLDS: Final[tuple[float, ...]] = (0.45, 0.55, 0.65)


class TokenDistribution(BaseModel):
    """Summary token-count percentiles for a chunked corpus."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    min: int = Field(default=0, ge=0, description="Minimum chunk token count.")
    p50: float = Field(default=0.0, ge=0.0, description="Median (50th percentile) chunk token count.")
    p95: float = Field(default=0.0, ge=0.0, description="95th percentile chunk token count.")
    max: int = Field(default=0, ge=0, description="Maximum chunk token count.")


class ChunkingStats(BaseModel):
    """Corpus health, cost, and latency metrics for a single budget chunking strategy."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    strategy: str = Field(min_length=1, description="Strategy identifier.")
    n_chunks: int = Field(ge=0, description="Total chunks produced.")
    token_distribution: TokenDistribution
    n_orphan_chunks: int = Field(ge=0, description="Chunks strictly below ORPHAN_MAX_TOKENS.")
    n_obese_chunks: int = Field(ge=0, description="Chunks strictly above OBESE_MIN_TOKENS.")
    extra_api_calls: int = Field(ge=0, description="Auxiliary embedding or LLM calls during chunking.")
    extra_cost_usd: float = Field(ge=0.0, description="Auxiliary chunking USD cost.")
    embedding_cost_usd: float = Field(ge=0.0, description="Estimated USD cost to embed all chunks.")
    total_cost_usd: float = Field(ge=0.0, description="Combined auxiliary and embedding USD cost.")
    latency_ms: float = Field(ge=0.0, description="Wall-clock chunking duration in milliseconds.")


class TopChunk(BaseModel):
    """Single retrieved chunk match scored by in-memory cosine similarity."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    chunk_id: str = Field(min_length=1, description="Matched chunk identifier.")
    cosine: float = Field(description="Cosine similarity rounded to 4 decimal places.")
    text_preview: str = Field(description="Single-line truncated preview of the chunk text.")


class QueryResult(BaseModel):
    """Top-k retrieval matches for one query under one chunking strategy."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    strategy: str = Field(min_length=1, description="Strategy identifier.")
    query: str = Field(min_length=1, description="Evaluation query text.")
    top_k: list[TopChunk] = Field(default_factory=list, description="Top-k ranked chunks.")


class TranscriptThresholdResult(BaseModel):
    """Segmentation statistics for ``TopicSegmentationChunker`` at a given similarity threshold."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    threshold: float = Field(ge=0.0, le=1.0, description="Cosine similarity breakpoint threshold.")
    n_chunks: int = Field(ge=0, description="Total topic chunks produced.")
    token_distribution: TokenDistribution
    n_orphan_chunks: int = Field(ge=0, description="Chunks strictly below ORPHAN_MAX_TOKENS.")
    n_obese_chunks: int = Field(ge=0, description="Chunks strictly above OBESE_MIN_TOKENS.")
    extra_api_calls: int = Field(ge=0, description="Utterance embedding API calls.")
    extra_cost_usd: float = Field(ge=0.0, description="Utterance embedding USD cost.")
    latency_ms: float = Field(ge=0.0, description="Wall-clock segmentation duration in milliseconds.")


def _preview(text: str, limit: int = _PREVIEW_LIMIT) -> str:
    """Collapse whitespace into a bounded single-line snippet for CLI and Markdown output."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[: limit - 1]}..."


def _summarize_tokens(chunks: Sequence[Chunk]) -> tuple[TokenDistribution, int, int, int]:
    """Compute token distribution, orphan/obese counts, and total tokens for a chunk sequence."""
    token_counts = [chunk.token_count for chunk in chunks]
    if not token_counts:
        return TokenDistribution(), 0, 0, 0
    distribution = TokenDistribution(
        min=min(token_counts),
        p50=round(percentile(token_counts, 50.0), 1),
        p95=round(percentile(token_counts, 95.0), 1),
        max=max(token_counts),
    )
    orphans = sum(1 for count in token_counts if count < ORPHAN_MAX_TOKENS)
    obese = sum(1 for count in token_counts if count > OBESE_MIN_TOKENS)
    return distribution, orphans, obese, sum(token_counts)


class ChunkingComparator:
    """Runs registered budget chunkers over one corpus and memoizes chunking results."""

    def __init__(
        self,
        chunkers: Mapping[str, Chunker | None],
        embedder: OpenAIEmbedder | None,
        *,
        embedding_model: str | None = None,
    ) -> None:
        """
        Initialize the comparator with a strategy registry and optional embedder.

        :param chunkers: Mapping of strategy names to ``Chunker`` instances or ``None``.
        :param embedder: Async ``OpenAIEmbedder`` for top-k retrieval (optional for stats-only runs).
        :param embedding_model: Embedding model name used for cost estimation (defaults to settings).
        """
        self._chunkers = dict(chunkers)
        self._embedder = embedder
        self._embedding_model = embedding_model or get_settings().embedding_model
        # Memoize per budgets list identity so compute_stats() + run_queries() never double-bill LLM chunkers.
        self._materialized_for: list[HistoricalBudget] | None = None
        self._results: dict[str, ChunkingResult] = {}
        self._skipped: dict[str, str] = {}

    async def _materialize(
        self,
        budgets: list[HistoricalBudget],
    ) -> tuple[dict[str, ChunkingResult], dict[str, str]]:
        """Chunk each available strategy once for the given ``budgets`` list."""
        # Identity check (`is`) avoids deep-comparing Pydantic lists across consecutive stats/query calls.
        if self._materialized_for is budgets:
            return self._results, self._skipped

        self._results = {}
        self._skipped = {}
        self._materialized_for = budgets

        log.info(
            "chunking_comparison_started",
            strategies=len(self._chunkers),
            budgets=len(budgets),
        )
        for name, chunker in self._chunkers.items():
            if chunker is None:
                log.warning(
                    "chunking_comparison_strategy_skipped",
                    strategy=name,
                    reason="missing_credentials",
                )
                self._skipped[name] = "missing_credentials"
                continue
            self._results[name] = await chunker.chunk(budgets)

        log.info(
            "chunking_comparison_completed",
            evaluated=len(self._results),
            skipped=len(self._skipped),
            budgets=len(budgets),
        )
        return self._results, self._skipped

    async def compute_stats(
        self,
        budgets: list[HistoricalBudget],
    ) -> tuple[dict[str, ChunkingStats], dict[str, str]]:
        """
        Compute corpus health and cost statistics for every available strategy.

        :param budgets: Historical budgets to evaluate.

        :return: Tuple of ``(stats_by_strategy, skipped_strategies)``.
        """
        results, skipped = await self._materialize(budgets)
        stats: dict[str, ChunkingStats] = {}
        for name, result in results.items():
            distribution, orphans, obese, total_tokens = _summarize_tokens(result.chunks)
            # Estimate downstream embedding cost from BPE tokens even when run_queries() is not called.
            embedding_cost = estimate_cost(self._embedding_model, total_tokens, 0) or 0.0
            total_cost = round(result.extra_cost_usd + embedding_cost, 6)
            stats[name] = ChunkingStats(
                strategy=name,
                n_chunks=len(result.chunks),
                token_distribution=distribution,
                n_orphan_chunks=orphans,
                n_obese_chunks=obese,
                extra_api_calls=result.extra_api_calls,
                extra_cost_usd=round(result.extra_cost_usd, 6),
                embedding_cost_usd=round(embedding_cost, 6),
                total_cost_usd=total_cost,
                latency_ms=result.latency_ms,
            )
        return stats, dict(skipped)

    async def run_queries(
        self,
        budgets: list[HistoricalBudget],
        queries: list[str],
        top_k: int = 3,
    ) -> dict[str, list[QueryResult]]:
        """
        Rank chunks by in-memory cosine similarity for each query and strategy.

        :param budgets: Historical budgets to evaluate.
        :param queries: Non-empty evaluation queries.
        :param top_k: Maximum matches returned per query.

        :return: Mapping of strategy name to ordered ``QueryResult`` entries.
        :raises ValueError: If ``queries`` is non-empty and no ``OpenAIEmbedder`` was provided.
        """
        if not queries:
            return {}
        if self._embedder is None:
            raise ValueError("OpenAIEmbedder is required to run retrieval queries.")

        results, _ = await self._materialize(budgets)
        # Batch all queries in one API call to avoid N sequential embedding round-trips.
        query_vectors = await self._embedder.embed_many(queries)
        output: dict[str, list[QueryResult]] = {}

        for name, result in results.items():
            chunks = result.chunks
            chunk_vectors = (
                await self._embedder.embed_many([chunk.text for chunk in chunks]) if chunks else []
            )

            per_query: list[QueryResult] = []
            for query, query_vec in zip(queries, query_vectors, strict=True):
                scored = sorted(
                    (
                        TopChunk(
                            chunk_id=chunk.chunk_id,
                            cosine=round(cosine_similarity(query_vec, chunk_vec), 4),
                            text_preview=_preview(chunk.text),
                        )
                        for chunk, chunk_vec in zip(chunks, chunk_vectors, strict=True)
                    ),
                    key=lambda item: item.cosine,
                    reverse=True,
                )
                per_query.append(QueryResult(strategy=name, query=query, top_k=scored[:top_k]))
            output[name] = per_query

        return output


async def evaluate_transcript_segmentation(
    transcripts: list[TranscriptDocument],
    embedder: OpenAIEmbedder,
    thresholds: Sequence[float] = DEFAULT_TRANSCRIPT_THRESHOLDS,
) -> list[TranscriptThresholdResult]:
    """
    Evaluate ``TopicSegmentationChunker`` across candidate cosine similarity thresholds.

    :param transcripts: Validated pseudonymized transcripts to segment.
    :param embedder: Async ``OpenAIEmbedder`` used for utterance vectorization.
    :param thresholds: Cosine similarity thresholds to benchmark.

    :return: Ordered list of ``TranscriptThresholdResult`` summaries.
    """
    results: list[TranscriptThresholdResult] = []
    for threshold in thresholds:
        chunker = TopicSegmentationChunker(embedder=embedder, similarity_threshold=threshold)
        chunking_result = await chunker.chunk(transcripts)
        distribution, orphans, obese, _ = _summarize_tokens(chunking_result.chunks)
        results.append(
            TranscriptThresholdResult(
                threshold=threshold,
                n_chunks=len(chunking_result.chunks),
                token_distribution=distribution,
                n_orphan_chunks=orphans,
                n_obese_chunks=obese,
                extra_api_calls=chunking_result.extra_api_calls,
                extra_cost_usd=round(chunking_result.extra_cost_usd, 6),
                latency_ms=chunking_result.latency_ms,
            )
        )
    return results
