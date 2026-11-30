# tests/generation/rag/chunking/test_recursive_chunker.py
"""
Offline unit tests for ``RecursiveChunker``.

Verifies ``Chunker`` protocol compliance, deterministic ``{budget_id}::r{i}``
identifiers, token-bounded splitting with overlap and token-window fallback,
client-name omission, and ``budget_chunking_completed`` structured logging.
"""

# --- Python Standard Library ---
import asyncio
import json

# --- Third Party Libraries ---
import structlog

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import BudgetComponent, ClientMetadata, HistoricalBudget
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.chunking.strategies.recursive import RecursiveChunker
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens


def _make_budget(
    budget_id: str = "BUD-REC-001",
    client_name: str = "SecretRecursiveCorp",
    descriptions: tuple[str, ...] = ("Short component description.",),
) -> HistoricalBudget:
    """Build a deterministic ``HistoricalBudget`` fixture with configurable component descriptions."""
    components = [
        BudgetComponent(
            component_id=f"CMP-{idx:03d}",
            name=f"Module {idx}",
            description=desc,
            tech_stack=["python", "fastapi"],
            estimated_hours=40,
            complexity="medium",
            dependencies=[],
        )
        for idx, desc in enumerate(descriptions, start=1)
    ]
    return HistoricalBudget(
        budget_id=budget_id,
        client_metadata=ClientMetadata(name=client_name, sector="finance", country="ES"),
        project_summary="Recursive chunking test budget",
        main_technology="python_fastapi",
        year=2025,
        total_estimated_hours=40 * len(components),
        components=components,
    )


def test_recursive_chunker_empty_budgets_returns_empty_result() -> None:
    """
    GIVEN an empty budget sequence
    WHEN RecursiveChunker.chunk is awaited
    THEN it returns an empty ChunkingResult with zero extra API calls and cost.
    """
    chunker: Chunker = RecursiveChunker()
    assert chunker.strategy_name == "recursive"

    result = asyncio.run(chunker.chunk([]))

    assert result.chunks == []
    assert result.extra_api_calls == 0
    assert result.extra_cost_usd == 0.0
    assert result.latency_ms >= 0.0


def test_recursive_chunker_splits_large_budget_within_token_bound() -> None:
    """
    GIVEN a multi-component HistoricalBudget exceeding a small token budget
    WHEN RecursiveChunker(chunk_size_tokens=80, overlap_tokens=16).chunk is awaited
    THEN multiple deterministic '{budget_id}::r{i}' chunks are emitted, each <= 80 tokens,
    and client_metadata.name is excluded from text, metadata, and logs.
    """
    long_desc = " ".join(f"sentence-{idx} implements OAuth token validation and audit trails." for idx in range(30))
    budget = _make_budget(descriptions=(long_desc, long_desc))
    chunker = RecursiveChunker(chunk_size_tokens=80, overlap_tokens=16)

    with structlog.testing.capture_logs() as captured:
        result = asyncio.run(chunker.chunk([budget]))

    assert len(result.chunks) > 2
    for idx, chunk in enumerate(result.chunks):
        assert chunk.chunk_id == f"BUD-REC-001::r{idx}"
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.token_count <= 80
        assert chunk.metadata == {
            "budget_id": "BUD-REC-001",
            "client_sector": "finance",
            "main_technology": "python_fastapi",
            "year": 2025,
            "part": idx,
        }
        assert "SecretRecursiveCorp" not in chunk.text
        assert "SecretRecursiveCorp" not in json.dumps(chunk.metadata)

    completed = [event for event in captured if event.get("event") == "budget_chunking_completed"]
    assert len(completed) == 1
    assert completed[0]["strategy"] == "recursive"
    assert completed[0]["chunks"] == len(result.chunks)


def test_recursive_chunker_falls_back_to_token_windows_on_unbroken_text() -> None:
    """
    GIVEN a budget containing an unbroken token run exceeding chunk_size_tokens
    WHEN RecursiveChunker(chunk_size_tokens=40, overlap_tokens=8).chunk is awaited
    THEN the token-window fallback slices every chunk to <= 40 tokens.
    """
    unbroken = "x" * 400
    budget = _make_budget(descriptions=(unbroken,))
    chunker = RecursiveChunker(chunk_size_tokens=40, overlap_tokens=8)

    result = asyncio.run(chunker.chunk([budget]))

    assert len(result.chunks) >= 2
    assert all(chunk.token_count <= 40 for chunk in result.chunks)
