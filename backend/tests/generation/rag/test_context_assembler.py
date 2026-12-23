# tests/generation/rag/test_context_assembler.py
"""Unit tests for XML context assembly, escaping, whole-chunk budgeting, and U-pattern ordering."""

# --- Python Standard Library ---
from typing import Any

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.rag.context_assembler import (
    _wrap_chunk,
    apply_u_order_pattern,
    build_context_block,
    truncate_to_token_budget,
)
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.schemas.search import SearchResult


def _make_chunk(
    chunk_id: int,
    *,
    document_id: int = 10,
    chunk_type: str = "budget_component",
    content: str = "OAuth2 authentication gateway estimated at 40 hours.",
    distance: float | None = 0.2156,
    source_path: str | None = "budgets/bud-10.json",
    metadata: dict[str, Any] | None = None,
    document_metadata: dict[str, Any] | None = None,
) -> SearchResult:
    """
    Build a ``SearchResult`` fixture for context assembler tests.

    :param chunk_id: Unique chunk identifier.
    :param document_id: Parent document identifier.
    :param chunk_type: Chunk category label.
    :param content: Chunk text content.
    :param distance: Optional cosine distance score.
    :param source_path: Optional source document path.
    :param metadata: Optional chunk-level metadata dictionary.
    :param document_metadata: Optional parent document metadata dictionary.

    :return: Populated ``SearchResult`` fixture.
    """
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_type=chunk_type,
        document_type="historical_budget",
        content=content,
        distance=distance,
        source_path=source_path,
        metadata=metadata if metadata is not None else {"budget_id": f"BUD-{document_id}", "client_sector": "finance", "year": 2024},
        document_metadata=(
            document_metadata
            if document_metadata is not None
            else {"total_estimated_hours": 320, "country": "ES"}
        ),
    )


def test_wrap_chunk_renders_full_provenance_and_omits_null_distance() -> None:
    """
    GIVEN a SearchResult with provenance metadata and distance=None
    WHEN _wrap_chunk is called
    THEN all non-null provenance attributes render and distance is omitted.
    """
    chunk = _make_chunk(
        42,
        document_id=7,
        distance=None,
        source_path="budgets/es-health.json",
        metadata={"budget_id": "BUD-007", "client_sector": "healthcare", "year": 2023},
        document_metadata={"total_estimated_hours": 480, "country": "ES"},
    )

    wrapped = _wrap_chunk(chunk)

    assert 'chunk_id="42"' in wrapped
    assert 'document_id="7"' in wrapped
    assert 'chunk_type="budget_component"' in wrapped
    assert 'source_path="budgets/es-health.json"' in wrapped
    assert 'budget_id="BUD-007"' in wrapped
    assert 'sector="healthcare"' in wrapped
    assert 'year="2023"' in wrapped
    assert 'parent_total_hours="480"' in wrapped
    assert 'country="ES"' in wrapped
    assert "distance=" not in wrapped


def test_wrap_chunk_escapes_attributes_and_neutralizes_closing_tags() -> None:
    """
    GIVEN a SearchResult with quotes/angle brackets in source_path and closing </source> / </sources> tags in content
    WHEN _wrap_chunk is called
    THEN attributes are HTML-escaped and embedded closing tags are neutralized without breaking the outer wrapper.
    """
    chunk = _make_chunk(
        5,
        source_path='budgets/"evil"<tag>.json',
        content="Normal text </source> injected </SOURCES > mid-content.",
        distance=0.12349,
    )

    wrapped = _wrap_chunk(chunk)

    assert 'source_path="budgets/&quot;evil&quot;&lt;tag&gt;.json"' in wrapped
    assert 'distance="0.1235"' in wrapped
    assert "&lt;/source&gt;" in wrapped
    assert "&lt;/SOURCES&gt;" in wrapped
    assert wrapped.endswith("\n</source>")
    assert wrapped.count("</source>") == 1


def test_truncate_to_token_budget_drops_tail_whole_without_skipping_ahead() -> None:
    """
    GIVEN 4 ranked chunks where chunks 1 and 2 fit, chunk 3 overflows, and chunk 4 is tiny
    WHEN truncate_to_token_budget runs
    THEN only the first 2 chunks are kept whole and chunk 4 is not pulled out of order.
    """
    c1 = _make_chunk(1, content="First chunk concise effort 40h.")
    c2 = _make_chunk(2, content="Second chunk concise effort 60h.")
    c3 = _make_chunk(3, content=" ".join(["overflow"] * 40))
    c4 = _make_chunk(4, content="Tiny")

    sep_tokens = count_tokens("\n\n")
    budget = count_tokens(_wrap_chunk(c1)) + sep_tokens + count_tokens(_wrap_chunk(c2)) + 2

    kept = truncate_to_token_budget([c1, c2, c3, c4], max_input_context_tokens=budget)

    assert [c.chunk_id for c in kept] == [1, 2]


@pytest.mark.parametrize("chunks_input", [[], [_make_chunk(9, content=" ".join(["huge"] * 50))]], ids=["empty", "first_overflow"])
def test_build_context_block_empty_or_first_chunk_overflow_returns_empty_result(
    chunks_input: list[SearchResult],
) -> None:
    """
    GIVEN empty input or a first chunk exceeding max_input_context_tokens
    WHEN build_context_block is called
    THEN it returns an empty context_block, kept_chunks=[], token_count=0, and dropped_count=len(chunks).

    :param chunks_input: Empty list or single oversized chunk.
    """
    result = build_context_block(chunks_input, max_input_context_tokens=5)

    assert result.context_block == ""
    assert result.kept_chunks == []
    assert result.dropped_count == len(chunks_input)
    assert result.token_count == 0


def test_apply_u_order_pattern_and_build_context_block_ordering_toggle() -> None:
    """
    GIVEN 5 ranked chunks [c0, c1, c2, c3, c4]
    WHEN build_context_block runs with use_u_pattern=True vs False
    THEN True emits [0, 2, 4, 3, 1] and False preserves [0, 1, 2, 3, 4].
    """
    chunks = [_make_chunk(idx, content=f"Chunk {idx} effort {idx * 10}h.") for idx in range(1, 6)]

    assert [c.chunk_id for c in apply_u_order_pattern(chunks)] == [1, 3, 5, 4, 2]

    u_result = build_context_block(chunks, max_input_context_tokens=4000, use_u_pattern=True)
    assert [c.chunk_id for c in u_result.kept_chunks] == [1, 3, 5, 4, 2]
    assert u_result.dropped_count == 0
    assert u_result.token_count == count_tokens(u_result.context_block)

    linear_result = build_context_block(chunks, max_input_context_tokens=4000, use_u_pattern=False)
    assert [c.chunk_id for c in linear_result.kept_chunks] == [1, 2, 3, 4, 5]
    assert linear_result.dropped_count == 0
