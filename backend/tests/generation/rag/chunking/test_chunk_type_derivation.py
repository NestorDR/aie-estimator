# tests/generation/rag/chunking/test_chunk_type_derivation.py

"""Unit tests for ``derive_chunk_type`` and ``build_chunk_metadata`` chunking helpers."""

# --- Python Standard Library ---
from typing import Any

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.rag.chunking.helpers import build_chunk_metadata, derive_chunk_type
from aie_estimator.schemas.embeddings import Chunk, ChunkingStrategy


@pytest.mark.parametrize(
    ("metadata", "strategy", "expected_chunk_type"),
    [
        ({"chunk_type": "transcript_topic"}, None, "transcript_topic"),
        ({"chunk_type": "  transcript_topic  "}, "structural", "transcript_topic"),
        ({"chunk_type": "   "}, "propositional", "budget_proposition"),
        ({"budget_id": "BUD-1", "level": "parent"}, "hierarchical", "budget_parent"),
        ({"budget_id": "BUD-1", "level": "child"}, "hierarchical", "budget_component"),
        ({"budget_id": "BUD-1"}, "structural", "budget_component"),
        ({"budget_id": "BUD-1"}, "contextual_retrieval", "budget_component"),
        ({"budget_id": "BUD-1"}, "propositional", "budget_proposition"),
        ({"budget_id": "BUD-1"}, "recursive", "budget_segment"),
        ({"budget_id": "BUD-1"}, "semantic", "budget_segment"),
        ({"budget_id": "BUD-1"}, None, "budget_component"),
    ],
    ids=[
        "explicit_transcript_topic",
        "explicit_trimmed",
        "blank_explicit_falls_back",
        "hierarchical_parent",
        "hierarchical_child",
        "structural",
        "contextual_retrieval",
        "propositional",
        "recursive",
        "semantic",
        "strategy_none",
    ],
)
def test_derive_chunk_type_maps_strategies_and_explicit_types(
    metadata: dict[str, Any],
    strategy: ChunkingStrategy | None,
    expected_chunk_type: str,
) -> None:
    """
    GIVEN a Chunk with strategy-specific metadata and an optional ChunkingStrategy
    WHEN derive_chunk_type is called
    THEN it returns the deterministic canonical chunks.chunk_type string.
    """
    chunk = Chunk(chunk_id="BUD-1::C1", text="Sample chunk", metadata=metadata, token_count=4)
    assert derive_chunk_type(chunk, strategy) == expected_chunk_type


def test_build_chunk_metadata_enriches_without_mutating_input() -> None:
    """
    GIVEN a Chunk with existing filterable metadata
    WHEN build_chunk_metadata is called with and without a strategy
    THEN it preserves original keys, adds chunk_id/token_count/(strategy), and leaves chunk.metadata untouched.
    """
    original_meta = {"budget_id": "BUD-1", "client_sector": "finance"}
    chunk = Chunk(chunk_id="BUD-1::AUTH-1", text="OAuth", metadata=original_meta, token_count=17)

    with_strategy = build_chunk_metadata(chunk, "structural")
    without_strategy = build_chunk_metadata(chunk, None)

    assert with_strategy == {
        "budget_id": "BUD-1",
        "client_sector": "finance",
        "chunk_id": "BUD-1::AUTH-1",
        "token_count": 17,
        "strategy": "structural",
    }
    assert without_strategy == {
        "budget_id": "BUD-1",
        "client_sector": "finance",
        "chunk_id": "BUD-1::AUTH-1",
        "token_count": 17,
    }
    assert "chunk_id" not in chunk.metadata
    assert "strategy" not in chunk.metadata
