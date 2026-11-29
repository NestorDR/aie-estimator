# src/aie_estimator/generation/rag/chunking/strategies/recursive.py
"""
Native recursive separator chunker for serialized historical budgets.

Splits serialized budget prose along a coarse-to-fine separator hierarchy
(paragraph, line, sentence, word, token window) sized via ``tiktoken`` so
chunks respect natural boundaries without adding LangChain dependencies.
"""

# --- Python Standard Library ---
import time
from typing import Final

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import Chunk, ChunkingResult, HistoricalBudget
from aie_estimator.generation.rag.chunking.helpers import finalize_chunking_result, serialize_budget
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens, get_encoding

_CHUNK_SIZE_TOKENS: Final[int] = 512
_OVERLAP_TOKENS: Final[int] = 80
_SEPARATORS: Final[tuple[str, ...]] = ("\n\n", "\n", ". ", " ", "")


def _split_by_tokens(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Slice ``text`` into fixed token windows when no finer separator can shrink it.

    :param text: Input text exceeding ``chunk_size`` tokens with no usable separator.
    :param chunk_size: Maximum tokens per window.
    :param overlap: Overlap tokens carried into the next window.

    :return: Non-empty stripped text windows bounded by ``chunk_size`` tokens.
    """
    encoding = get_encoding()
    tokens = encoding.encode(text)
    # Limit step to >= 1 so misconfigured overlap >= chunk_size cannot cause an infinite loop.
    step = max(1, chunk_size - overlap)
    pieces: list[str] = []
    start = 0
    while start < len(tokens):
        piece = encoding.decode(tokens[start : start + chunk_size]).strip()
        if piece:
            pieces.append(piece)
        # Stop once the window reaches the end of tokens; another step would only re-emit a trailing slice.
        if start + chunk_size >= len(tokens):
            break
        start += step
    return pieces


def _carry_overlap(parts: list[str], separator: str, overlap_tokens: int) -> list[str]:
    """
    Retain trailing segments from the previous chunk up to ``overlap_tokens``.

    :param parts: Segments that formed the just-flushed chunk.
    :param separator: Separator used to join segments.
    :param overlap_tokens: Maximum overlap token budget.

    :return: Ordered suffix of ``parts`` fitting within ``overlap_tokens``.
    """
    if overlap_tokens <= 0 or not parts:
        return []
    # Walk backwards from the end of the flushed chunk to keep the most recent context in original order.
    retained: list[str] = []
    for part in reversed(parts):
        candidate = separator.join([part, *retained])
        if count_tokens(candidate) > overlap_tokens:
            break
        retained.insert(0, part)
    return retained


def _split_recursive(
    text: str,
    separators: tuple[str, ...],
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """
    Recursively split ``text`` along ``separators`` into token-bounded chunks.

    :param text: Text to split.
    :param separators: Ordered coarse-to-fine separator tuple ending with ``""``.
    :param chunk_size: Maximum BPE tokens per output chunk.
    :param overlap: Target overlap tokens between consecutive merged chunks.

    :return: Ordered list of non-empty chunk strings.
    """
    stripped = text.strip()
    if not stripped:
        return []
    if count_tokens(stripped) <= chunk_size:
        return [stripped]

    separator = ""
    remaining_separators: tuple[str, ...] = ()
    for idx, candidate in enumerate(separators):
        if candidate == "" or candidate in stripped:
            separator = candidate
            remaining_separators = separators[idx + 1 :]
            break

    if separator == "":
        return _split_by_tokens(stripped, chunk_size, overlap)

    raw_parts = [part.strip() for part in stripped.split(separator) if part.strip()]
    chunks: list[str] = []
    current: list[str] = []

    for part in raw_parts:
        if count_tokens(part) > chunk_size:
            # Flush accumulated smaller parts first so the oversized segment splits cleanly at a finer separator.
            if current:
                chunks.append(separator.join(current))
                current = []
            chunks.extend(_split_recursive(part, remaining_separators or ("",), chunk_size, overlap))
            continue

        candidate = separator.join([*current, part]) if current else part
        if count_tokens(candidate) <= chunk_size:
            current.append(part)
            continue

        chunks.append(separator.join(current))
        # Carry trailing segments as overlap, dropping oldest ones if needed so adding `part` stays <= chunk_size.
        overlapped = _carry_overlap(current, separator, overlap)
        while overlapped and count_tokens(separator.join([*overlapped, part])) > chunk_size:
            overlapped.pop(0)
        current = [*overlapped, part]

    if current:
        chunks.append(separator.join(current))
    return chunks


class RecursiveChunker:
    """Chunks serialized historical budgets recursively by natural separators and token limits."""

    strategy_name: Final[str] = "recursive"

    def __init__(
        self,
        chunk_size_tokens: int = _CHUNK_SIZE_TOKENS,
        overlap_tokens: int = _OVERLAP_TOKENS,
    ) -> None:
        """
        Configure token window bounds for recursive budget splitting.

        :param chunk_size_tokens: Maximum BPE tokens per chunk.
        :param overlap_tokens: Target BPE token overlap between adjacent chunks.
        """
        self._chunk_size_tokens = chunk_size_tokens
        self._overlap_tokens = overlap_tokens

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        """
        Split serialized budgets recursively into token-bounded chunks.

        :param budgets: Ordered list of historical budgets.

        :return: Immutable ``ChunkingResult`` with deterministic ``{budget_id}::r{i}`` chunks.
        """
        started_at = time.perf_counter()
        chunks: list[Chunk] = []
        for budget in budgets:
            serialized = serialize_budget(budget)
            pieces = _split_recursive(serialized, _SEPARATORS, self._chunk_size_tokens, self._overlap_tokens)
            for idx, piece in enumerate(pieces):
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::r{idx}",
                        text=piece,
                        metadata={
                            "budget_id": budget.budget_id,
                            "client_sector": budget.client_metadata.sector,
                            "main_technology": budget.main_technology,
                            "year": budget.year,
                            "part": idx,
                        },
                        token_count=count_tokens(piece),
                    )
                )
        return finalize_chunking_result(
            strategy=self.strategy_name,
            budgets_count=len(budgets),
            chunks=chunks,
            started_at=started_at,
        )
