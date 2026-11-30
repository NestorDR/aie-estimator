# src/aie_estimator/generation/rag/chunking/transcript.py
"""
Async semantic topic-segmentation chunker for pseudonymized meeting transcripts.

Parses ``[HH:MM:SS] Speaker: text`` turns (with blank-line paragraph fallback for
untagged legacy transcripts), detects topic shifts via ``OpenAIEmbedder`` and stdlib
``cosine_similarity``, and emits ``{meeting_id}::topic-{idx}`` chunks with PII-safe
contextual headers and flat JSONB-compatible metadata. Kept standalone outside
``Chunker(Protocol)`` until Pre-Session 08 unifies multi-document persistence.
"""

# --- Python Standard Library ---
from collections import Counter
from dataclasses import dataclass
import math
import time
from typing import Final

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import Chunk, ChunkingResult, TranscriptDocument
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.generation.rag.analysis.similarity import cosine_similarity
from aie_estimator.generation.rag.chunking.helpers import finalize_chunking_result
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.settings import get_settings
from aie_estimator.utils.constants import BLANK_LINE_SPLIT_RE, TRANSCRIPT_TURN_RE

_MIN_UTTERANCES_FOR_SEGMENTATION: Final[int] = 3
_DEFAULT_MIN_CHUNK_TOKENS: Final[int] = 50
_DEFAULT_MAX_CHUNK_TOKENS: Final[int] = 800


@dataclass(slots=True)
class Utterance:
    """Single parsed speaker turn or legacy paragraph block within a transcript."""

    speaker: str | None
    text: str
    timestamp: str | None


def _parse_utterances(raw_text: str) -> list[Utterance]:
    """
    Parse raw transcript text into ordered ``Utterance`` units.

    Supports ``[HH:MM:SS] Speaker: text`` turns (appending non-matching continuation
    lines to the preceding utterance) and falls back to blank-line paragraph blocks
    when no timestamped speaker tags are present.

    :param raw_text: Pseudonymized plain-text transcript body.

    :return: Ordered list of non-empty ``Utterance`` records.
    """
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    # Pre-match once to detect tagged mode vs. legacy paragraph fallback without running the regex twice.
    matched_lines = [(line, TRANSCRIPT_TURN_RE.match(line)) for line in lines]
    if any(match is not None for _, match in matched_lines):
        utterances: list[Utterance] = []
        for line, match in matched_lines:
            if match is not None:
                content = match.group("text").strip()
                if not content:
                    continue
                utterances.append(
                    Utterance(
                        speaker=match.group("speaker").strip(),
                        text=content,
                        timestamp=match.group("ts").strip(),
                    )
                )
            elif utterances:
                # Continuation lines belong to the preceding speaker turn rather than forming orphan turns.
                utterances[-1].text = f"{utterances[-1].text} {line}"
            else:
                utterances.append(Utterance(speaker=None, text=line, timestamp=None))
        return utterances

    blocks = [block.strip() for block in BLANK_LINE_SPLIT_RE.split(raw_text.strip()) if block.strip()]
    return [Utterance(speaker=None, text=block, timestamp=None) for block in blocks]


def _format_utterance(utterance: Utterance) -> str:
    """Format an utterance with its speaker label when present."""
    return f"{utterance.speaker}: {utterance.text}" if utterance.speaker else utterance.text


class TopicSegmentationChunker:
    """Async transcript chunker that detects topic shifts between consecutive utterances."""

    strategy_name: Final[str] = "topic_segmentation"

    def __init__(
        self,
        embedder: OpenAIEmbedder,
        *,
        similarity_threshold: float | None = None,
        min_chunk_tokens: int | None = None,
        max_chunk_tokens: int | None = None,
    ) -> None:
        """
        Initialize the transcript topic segmenter.

        :param embedder: Async ``OpenAIEmbedder`` used to vectorize utterances.
        :param similarity_threshold: Cosine similarity below which a topic boundary is considered.
        :param min_chunk_tokens: Minimum tokens required before a similarity drop triggers a split.
        :param max_chunk_tokens: Maximum tokens per block before forcing a split at an utterance boundary.
        """
        settings = get_settings()
        self._embedder = embedder
        self._similarity_threshold = (
            similarity_threshold if similarity_threshold is not None else settings.transcript_similarity_threshold
        )
        self._min_chunk_tokens = (
            min_chunk_tokens if min_chunk_tokens is not None else _DEFAULT_MIN_CHUNK_TOKENS
        )
        self._max_chunk_tokens = (
            max_chunk_tokens if max_chunk_tokens is not None else _DEFAULT_MAX_CHUNK_TOKENS
        )
        self._embedding_model = settings.embedding_model
        self._batch_size = settings.embedding_batch_size

    async def chunk(self, transcripts: list[TranscriptDocument]) -> ChunkingResult:
        """
        Segment pseudonymized transcripts into coherent topic-level chunks.

        Callers must pass already-pseudonymized text from ``ingestion/pii/``.

        :param transcripts: Ordered list of validated ``TranscriptDocument`` inputs.

        :return: Immutable ``ChunkingResult`` with topic chunks and embedding telemetry.
        """
        started_at = time.perf_counter()
        chunks: list[Chunk] = []
        extra_api_calls = 0
        extra_cost_usd = 0.0

        for transcript in transcripts:
            utterances = _parse_utterances(transcript.raw_text)
            if not utterances:
                continue

            if len(utterances) < _MIN_UTTERANCES_FOR_SEGMENTATION:
                # Short transcripts (< 3 utterances) cannot form meaningful multi-topic shifts,
                # so keep them as a single block and skip the embedding API call.
                blocks = [utterances]
            else:
                vectors = await self._embedder.embed_many([u.text for u in utterances])
                extra_api_calls += math.ceil(len(utterances) / self._batch_size)
                utterance_tokens = sum(count_tokens(u.text) for u in utterances)
                extra_cost_usd += estimate_cost(self._embedding_model, utterance_tokens, 0) or 0.0
                blocks = self._group_utterances(utterances, vectors)

            # Omit client names and speaker lists from embedded headers so vectors stay free of PII.
            sector_part = f" | Sector: {transcript.metadata.sector}" if transcript.metadata.sector else ""
            header = (
                f"[Meeting: {transcript.meeting_id} | Date: {transcript.metadata.meeting_date}"
                f" | Phase: {transcript.metadata.phase}{sector_part}]"
            )
            for block_index, block in enumerate(blocks):
                chunks.append(self._build_chunk(transcript.meeting_id, header, block_index, block))

        return finalize_chunking_result(
            strategy=self.strategy_name,
            items_count=len(transcripts),
            chunks=chunks,
            started_at=started_at,
            extra_api_calls=extra_api_calls,
            extra_cost_usd=round(extra_cost_usd, 6),
            event_name="transcript_chunking_completed",
            item_key="transcripts",
        )

    def _group_utterances(self, utterances: list[Utterance], vectors: list[list[float]]) -> list[list[Utterance]]:
        """Group utterances into topic blocks using similarity threshold and min/max token guards."""
        blocks: list[list[Utterance]] = []
        current_block: list[Utterance] = [utterances[0]]
        current_tokens = count_tokens(_format_utterance(utterances[0]))

        for idx in range(1, len(utterances)):
            next_utterance = utterances[idx]
            next_tokens = count_tokens(_format_utterance(next_utterance))
            similarity = cosine_similarity(vectors[idx - 1], vectors[idx])

            exceeds_max = current_tokens + next_tokens > self._max_chunk_tokens
            # Suppress similarity splits until min_chunk_tokens is reached to avoid orphan greeting chunks.
            semantic_shift = (
                similarity < self._similarity_threshold and current_tokens >= self._min_chunk_tokens
            )
            if exceeds_max or semantic_shift:
                blocks.append(current_block)
                current_block = [next_utterance]
                current_tokens = next_tokens
            else:
                current_block.append(next_utterance)
                current_tokens += next_tokens

        blocks.append(current_block)
        return blocks

    def _build_chunk(
        self,
        meeting_id: str,
        header: str,
        block_index: int,
        block: list[Utterance],
    ) -> Chunk:
        """Render a topic block into a ``Chunk`` with flat JSONB-compatible metadata."""
        body = "\n".join(_format_utterance(u) for u in block)
        text = f"{header}\n\n{body}"

        speaker_counts = Counter(u.speaker for u in block if u.speaker)
        dominant_speaker = speaker_counts.most_common(1)[0][0] if speaker_counts else None
        timestamps = [u.timestamp for u in block if u.timestamp]

        return Chunk(
            chunk_id=f"{meeting_id}::topic-{block_index}",
            text=text,
            metadata={
                "meeting_id": meeting_id,
                "block_index": block_index,
                # Comma-joined string keeps Chunk.metadata strictly flat JSON primitives for s08.0 JSONB filters.
                "speakers": ", ".join(sorted(speaker_counts)),
                "dominant_speaker": dominant_speaker,
                "start_timestamp": timestamps[0] if timestamps else None,
                "end_timestamp": timestamps[-1] if timestamps else None,
                "utterance_count": len(block),
                "chunk_type": "transcript_topic",
            },
            token_count=count_tokens(text),
        )
