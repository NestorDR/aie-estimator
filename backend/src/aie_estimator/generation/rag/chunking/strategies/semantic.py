# src/aie_estimator/generation/rag/chunking/strategies/semantic.py
"""
Native async semantic-breakpoint chunker for serialized historical budgets.

Splits serialized budget prose into sentences, embeds them asynchronously via
``OpenAIEmbedder``, and cuts at adjacent cosine-distance spikes above a
configurable percentile threshold without adding LangChain or NumPy dependencies.
"""

# --- Python Standard Library ---
import math
import re
import time
from typing import Final

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import Chunk, ChunkingResult, HistoricalBudget
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.generation.rag.analysis.similarity import cosine_similarity
from aie_estimator.generation.rag.chunking.helpers import finalize_chunking_result, serialize_budget
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.settings import get_settings

# Split on sentence-ending punctuation followed by whitespace, or on one or more newlines.
_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_sentences(text: str) -> list[str]:
    """
    Split serialized budget text into non-empty sentence units.

    :param text: Serialized budget prose.

    :return: Ordered list of stripped non-empty sentences.
    """
    return [segment.strip() for segment in _SENTENCE_SPLIT_RE.split(text) if segment.strip()]


def _percentile(values: list[float], percentile: float) -> float:
    """
    Compute the nearest-rank percentile of a non-empty numeric list.

    :param values: Non-empty list of distance values.
    :param percentile: Target percentile in ``[0.0, 100.0]``.

    :return: Nearest-rank percentile threshold.
    """
    ordered = sorted(values)
    return ordered[int((percentile / 100.0) * (len(ordered) - 1))]


class SemanticChunker:
    """Async chunking strategy that splits serialized budgets at semantic shifts."""

    strategy_name: Final[str] = "semantic"

    def __init__(
        self,
        embedder: OpenAIEmbedder,
        *,
        breakpoint_percentile: float | None = None,
    ) -> None:
        """
        Initialize the semantic chunker with an async embedder and breakpoint threshold.

        :param embedder: Async ``OpenAIEmbedder`` used to vectorize sentences.
        :param breakpoint_percentile: Distance percentile above which to split (defaults to settings).
        """
        settings = get_settings()
        self._embedder = embedder
        self._breakpoint_percentile = (
            breakpoint_percentile if breakpoint_percentile is not None else settings.semantic_breakpoint_percentile
        )
        self._embedding_model = settings.embedding_model
        self._batch_size = settings.embedding_batch_size

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        """
        Split historical budgets at adjacent sentence cosine-distance breakpoints.

        :param budgets: Ordered list of historical budgets to chunk.

        :return: Immutable ``ChunkingResult`` with semantic chunks and embedding cost telemetry.
        """
        started_at = time.perf_counter()
        chunks: list[Chunk] = []
        extra_api_calls = 0
        extra_cost_usd = 0.0

        for budget in budgets:
            sentences = _split_sentences(serialize_budget(budget))

            if len(sentences) == 1:
                # A single sentence has no adjacent pairs to compare, 
                # so it forms one group/chunk without an embedding call.
                groups = sentences
            else:
                vectors = await self._embedder.embed_many(sentences)
                extra_api_calls += math.ceil(len(sentences) / self._batch_size)
                sentence_tokens = sum(count_tokens(sentence) for sentence in sentences)
                extra_cost_usd += estimate_cost(self._embedding_model, sentence_tokens, 0) or 0.0

                distances = [
                    1.0 - cosine_similarity(vectors[i], vectors[i + 1])
                    for i in range(len(vectors) - 1)
                ]
                threshold = _percentile(distances, self._breakpoint_percentile)

                # Each completed sentence group in `groups` becomes one Chunk.
                groups = []
                current_group: list[str] = [sentences[0]]

                for idx, distance in enumerate(distances):
                    # Distance exceeded threshold: close the current group and start a new one.
                    if distance > threshold:
                        groups.append(" ".join(current_group))
                        current_group = [sentences[idx + 1]]

                    # Distance within threshold: keep adding sentences to the current group.
                    else:
                        current_group.append(sentences[idx + 1])
                
                groups.append(" ".join(current_group))

            for part_index, group in enumerate(groups):
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::sem{part_index}",
                        text=group,
                        metadata={
                            "budget_id": budget.budget_id,
                            "client_sector": budget.client_metadata.sector,
                            "main_technology": budget.main_technology,
                            "year": budget.year,
                            "part": part_index,
                        },
                        token_count=count_tokens(group),
                    )
                )

        return finalize_chunking_result(
            strategy=self.strategy_name,
            budgets_count=len(budgets),
            chunks=chunks,
            started_at=started_at,
            extra_api_calls=extra_api_calls,
            extra_cost_usd=round(extra_cost_usd, 6),
        )
