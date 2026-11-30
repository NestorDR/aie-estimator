# tests/generation/rag/test_semantic_chunker.py
"""Offline unit tests for SemanticChunker."""

# --- Python Standard Library ---
from unittest.mock import AsyncMock

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import BudgetComponent, ClientMetadata, HistoricalBudget
from aie_estimator.generation.rag.chunking.strategies.semantic import SemanticChunker


def _make_budget(budget_id: str = "BUD-1", description: str = "First sentence. Second sentence.") -> HistoricalBudget:
    return HistoricalBudget(
        budget_id=budget_id,
        client_metadata=ClientMetadata(name="Secret Acme Corp", sector="finance", country="ES"),
        project_summary="Payment platform",
        main_technology="Python",
        year=2025,
        total_estimated_hours=40,
        components=[
            BudgetComponent(
                component_id="COMP-1",
                name="Auth",
                description=description,
                tech_stack=["FastAPI"],
                estimated_hours=40,
                complexity="medium",
            )
        ],
    )


@pytest.mark.anyio
async def test_semantic_chunker_splits_at_cosine_breakpoint_and_omits_client_name() -> None:
    """
    GIVEN a budget with a sharp embedding shift between sentences
    WHEN SemanticChunker.chunk() runs
    THEN it splits at the breakpoint, omits client_metadata.name, and reports API call and USD cost.
    """
    embedder = AsyncMock()

    async def fake_embed_many(texts: list[str]) -> list[list[float]]:
        # First 4 sentences cluster near [1, 0]; remaining sentences shift sharply to [0, 1].
        vectors = [[1.0, 0.0] if i < 4 else [0.0, 1.0] for i in range(len(texts))]
        return vectors

    embedder.embed_many.side_effect = fake_embed_many
    chunker = SemanticChunker(
        embedder=embedder,
        breakpoint_percentile=80.0,
    )

    result = await chunker.chunk([_make_budget()])

    assert len(result.chunks) == 2
    assert result.chunks[0].chunk_id == "BUD-1::sem0"
    assert result.chunks[1].chunk_id == "BUD-1::sem1"
    assert result.chunks[0].metadata["part"] == 0
    assert result.chunks[1].metadata["part"] == 1
    assert all("Secret Acme Corp" not in chunk.text for chunk in result.chunks)
    assert result.extra_api_calls == 1
    assert result.extra_cost_usd > 0.0


@pytest.mark.anyio
async def test_semantic_chunker_single_sentence_skips_embedding_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN a budget that collapses to a single sentence
    WHEN SemanticChunker.chunk() runs
    THEN it emits one chunk without calling embed_many.
    """
    embedder = AsyncMock()
    monkeypatch.setattr(
        "aie_estimator.generation.rag.chunking.strategies.semantic._split_sentences",
        lambda _text: ["Single sentence only."],
    )
    chunker = SemanticChunker(embedder=embedder)

    result = await chunker.chunk([_make_budget()])

    embedder.embed_many.assert_not_awaited()
    assert len(result.chunks) == 1
    assert result.extra_api_calls == 0
    assert result.extra_cost_usd == 0.0


@pytest.mark.anyio
async def test_semantic_chunker_empty_budgets_returns_empty_result() -> None:
    """
    GIVEN an empty budget sequence
    WHEN SemanticChunker.chunk() runs
    THEN it returns zero chunks and zero extra cost.
    """
    embedder = AsyncMock()
    result = await SemanticChunker(embedder=embedder).chunk([])

    assert result.chunks == []
    assert result.extra_api_calls == 0
    assert result.extra_cost_usd == 0.0
