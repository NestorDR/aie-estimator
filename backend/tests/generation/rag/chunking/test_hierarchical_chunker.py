# tests/generation/rag/chunking/test_hierarchical_chunker.py
"""
Offline unit tests for ``HierarchicalChunker``.

Verifies ``Chunker`` protocol compliance, parent-child cardinality (``1 + K``),
deterministic ``{budget_id}::parent`` and ``{budget_id}::{component_id}`` IDs,
JSONB-compatible hierarchy metadata, and client-name omission.
"""

# --- Python Standard Library ---
import asyncio
import json

# --- Third Party Libraries ---
import structlog

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import BudgetComponent, ClientMetadata, HistoricalBudget
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.chunking.strategies.hierarchical import HierarchicalChunker
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens


def _make_budget(
    budget_id: str = "BUD-HIER-001",
    client_name: str = "HiddenParentCorp",
    component_ids: tuple[str, ...] = ("AUTH-001", "PAY-002"),
) -> HistoricalBudget:
    """Build a deterministic ``HistoricalBudget`` fixture."""
    components = [
        BudgetComponent(
            component_id=component_id,
            name=f"Component {component_id}",
            description=f"Details for {component_id}.",
            tech_stack=["python", "postgresql"],
            estimated_hours=60,
            complexity="high",
            dependencies=[],
        )
        for component_id in component_ids
    ]
    return HistoricalBudget(
        budget_id=budget_id,
        client_metadata=ClientMetadata(name=client_name, sector="healthcare", country="ES"),
        project_summary="Clinical portal modernization",
        main_technology="python_fastapi",
        year=2025,
        total_estimated_hours=60 * len(components),
        components=components,
    )


def test_hierarchical_chunker_empty_budgets_returns_empty_result() -> None:
    """
    GIVEN an empty budget sequence
    WHEN HierarchicalChunker.chunk is awaited
    THEN an empty ChunkingResult is returned with zero extra API calls and cost.
    """
    chunker: Chunker = HierarchicalChunker()
    assert chunker.strategy_name == "hierarchical"

    result = asyncio.run(chunker.chunk([]))

    assert result.chunks == []
    assert result.extra_api_calls == 0
    assert result.extra_cost_usd == 0.0


def test_hierarchical_chunker_emits_parent_and_children_with_jsonb_metadata() -> None:
    """
    GIVEN a HistoricalBudget with two components
    WHEN HierarchicalChunker.chunk is awaited
    THEN 3 chunks are returned (1 parent followed by 2 children) with flat JSONB-compatible metadata
    and zero client_metadata.name leakage.
    """
    budget = _make_budget()

    with structlog.testing.capture_logs() as captured:
        result = asyncio.run(HierarchicalChunker().chunk([budget]))

    assert len(result.chunks) == 3
    parent, child_one, child_two = result.chunks

    assert parent.chunk_id == "BUD-HIER-001::parent"
    assert parent.token_count == count_tokens(parent.text)
    assert parent.metadata == {
        "budget_id": "BUD-HIER-001",
        "client_sector": "healthcare",
        "main_technology": "python_fastapi",
        "year": 2025,
        "level": "parent",
    }

    assert child_one.chunk_id == "BUD-HIER-001::AUTH-001"
    assert child_one.metadata["level"] == "child"
    assert child_one.metadata["parent_chunk_id"] == "BUD-HIER-001::parent"
    assert child_two.chunk_id == "BUD-HIER-001::PAY-002"
    assert child_two.metadata["level"] == "child"
    assert child_two.metadata["parent_chunk_id"] == "BUD-HIER-001::parent"

    for chunk in result.chunks:
        assert "HiddenParentCorp" not in chunk.text
        assert "HiddenParentCorp" not in json.dumps(chunk.metadata)

    completed = [event for event in captured if event.get("event") == "budget_chunking_completed"]
    assert len(completed) == 1
    assert completed[0]["strategy"] == "hierarchical"
    assert completed[0]["chunks"] == 3
