# src/aie_estimator/generation/rag/context_assembler.py
"""
Format retrieved budget chunks into ``<source>`` XML blocks for the LLM prompt.

Wraps each chunk with its parent budget details (budget ID, sector, year, total hours,
and country), drops whole chunks from the end if adding them would exceed the input token
limit measured in BPE (Byte Pair Encoding) tokens, and optionally places the best chunks
at the start and end of the context (U-pattern) so the LLM pays more attention to them.
"""

# --- Python Standard Library ---
import html
import re
from typing import Final

# --- App modules ---
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.schemas.rag_estimation import AssembleResult
from aie_estimator.schemas.search import SearchResult

# Match literal closing </source> or </sources> tags (including whitespace/case variants) inside untrusted chunk text.
_CLOSING_SOURCE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"</\s*(sources?)\s*>", re.IGNORECASE)
_CHUNK_SEPARATOR: Final[str] = "\n\n"


def _wrap_chunk(chunk: SearchResult) -> str:
    """
    Format one retrieved chunk as an XML ``<source>`` block with its parent budget details safely escaped.

    :param chunk: Ranked retrieval result to wrap.

    :return: Escaped XML ``<source ...>...</source>`` string.
    """
    metadata = chunk.metadata
    doc_metadata = chunk.document_metadata
    year_value = metadata.get("year") if metadata.get("year") is not None else doc_metadata.get("year")

    optional_attrs: list[tuple[str, object | None]] = [
        ("source_path", chunk.source_path),
        ("budget_id", metadata.get("budget_id") or doc_metadata.get("budget_id")),
        ("sector", metadata.get("client_sector") or doc_metadata.get("client_sector")),
        ("year", year_value),
        ("distance", f"{chunk.distance:.4f}" if chunk.distance is not None else None),
        ("parent_total_hours", doc_metadata.get("total_estimated_hours")),
        ("country", doc_metadata.get("country")),
    ]

    attrs = [
        f'chunk_id="{html.escape(str(chunk.chunk_id), quote=True)}"',
        f'document_id="{html.escape(str(chunk.document_id), quote=True)}"',
        f'chunk_type="{html.escape(str(chunk.chunk_type), quote=True)}"',
    ]
    for name, value in optional_attrs:
        if value is not None:
            attrs.append(f'{name}="{html.escape(str(value), quote=True)}"')

    # Escape any </source> text inside the chunk so it cannot close our XML tag early.
    safe_content = _CLOSING_SOURCE_TAG_RE.sub(r"&lt;/\1&gt;", chunk.content)
    return f"<source {' '.join(attrs)}>\n{safe_content}\n</source>"


def apply_u_order_pattern(chunks: list[SearchResult]) -> list[SearchResult]:
    """
    Put the highest-ranked chunks at the beginning and end of the list (U-pattern).

    LLMs pay more attention to the start and end of long prompts than the middle, so this
    puts rank 1 at the start, rank 2 at the end, rank 3 second, and so on
    (for example, ``[0, 1, 2, 3, 4]`` -> ``[0, 2, 4, 3, 1]``).

    :param chunks: Relevance-ordered list of chunks.

    :return: Reordered list of chunks.
    """
    return chunks[0::2] + list(reversed(chunks[1::2]))


def truncate_to_token_budget(chunks: list[SearchResult], max_input_context_tokens: int) -> list[SearchResult]:
    """
    Keep whole chunks from best to worst until the next chunk would exceed ``max_input_context_tokens``.

    Counts tokens in BPE (Byte Pair Encoding) units including each ``<source>`` wrapper
    and the blank-line separators between blocks, and never cuts a chunk in half or
    skips ahead to smaller lower-ranked chunks.

    :param chunks: Ranked retrieval results in relevance order.
    :param max_input_context_tokens: Maximum BPE (Byte Pair Encoding) tokens allowed for the input context.

    :return: Prefix of ``chunks`` that fits inside the input token limit.
    """
    if not chunks:
        return []

    separator_tokens = count_tokens(_CHUNK_SEPARATOR)
    kept: list[SearchResult] = []
    used_tokens = 0

    for chunk in chunks:
        chunk_tokens = count_tokens(_wrap_chunk(chunk))
        needed_tokens = chunk_tokens + (separator_tokens if kept else 0)
        if used_tokens + needed_tokens > max_input_context_tokens:
            break
        kept.append(chunk)
        used_tokens += needed_tokens

    return kept


def build_context_block(
    chunks: list[SearchResult],
    *,
    max_input_context_tokens: int,
    use_u_pattern: bool = True,
) -> AssembleResult:
    """
    Drop chunks past the input token limit, optionally apply U-pattern ordering, and join as XML.

    :param chunks: Ranked retrieval results in incoming relevance order.
    :param max_input_context_tokens: Maximum BPE (Byte Pair Encoding) tokens allowed for the input context.
    :param use_u_pattern: If ``True``, put the best chunks at the start and end of the context (and weaker ones in the middle) so the LLM pays more attention to them.

    :return: ``AssembleResult`` with the XML context block, kept chunks, dropped count, and token count.
    """
    kept = truncate_to_token_budget(chunks, max_input_context_tokens)
    if not kept:
        return AssembleResult(
            context_block="",
            kept_chunks=[],
            dropped_count=len(chunks),
            token_count=0,
        )

    ordered = apply_u_order_pattern(kept) if use_u_pattern else kept
    context_block = _CHUNK_SEPARATOR.join(_wrap_chunk(chunk) for chunk in ordered)
    return AssembleResult(
        context_block=context_block,
        kept_chunks=ordered,
        dropped_count=len(chunks) - len(ordered),
        token_count=count_tokens(context_block),
    )
