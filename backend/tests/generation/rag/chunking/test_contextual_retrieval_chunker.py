# tests/generation/rag/test_contextual_retrieval_chunker.py
"""Offline unit tests for ContextualRetrievalChunker."""

# --- Python Standard Library ---
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import BudgetComponent, ClientMetadata, HistoricalBudget
from aie_estimator.generation.rag.chunking.strategies.contextual_retrieval import ContextualRetrievalChunker


def _make_budget(component_count: int = 2) -> HistoricalBudget:
    components = [
        BudgetComponent(
            component_id=f"COMP-{idx}",
            name=f"Service {idx}",
            description=f"Handles domain {idx}.",
            tech_stack=["FastAPI"],
            estimated_hours=15,
            complexity="medium",
        )
        for idx in range(component_count)
    ]
    return HistoricalBudget(
        budget_id="BUD-1",
        client_metadata=ClientMetadata(name="Secret Bank", sector="finance", country="ES"),
        project_summary="Banking platform",
        main_technology="Python",
        year=2025,
        total_estimated_hours=30,
        components=components,
    )


@pytest.mark.anyio
async def test_contextual_retrieval_primes_cache_and_accounts_cached_cost() -> None:
    """
    GIVEN a multi-component budget and mocked AsyncAnthropic responses with cache write/read usage
    WHEN ContextualRetrievalChunker.chunk() runs
    THEN component 0 primes the ephemeral cache before component 1, and cache costs are summed.
    """
    call_order: list[str] = []

    async def fake_create(**kwargs: Any) -> SimpleNamespace:
        system_block = kwargs["system"][0]
        assert system_block["cache_control"] == {"type": "ephemeral"}
        assert "Secret Bank" not in system_block["text"]
        user_msg = kwargs["messages"][0]["content"]
        is_first = "Service 0" in user_msg
        call_order.append("COMP-0" if is_first else "COMP-1")
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=1000 if is_first else 0,
            cache_read_input_tokens=0 if is_first else 1000,
        )
        return SimpleNamespace(
            content=[SimpleNamespace(text="Situating context for component.")],
            usage=usage,
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=fake_create)))
    chunker = ContextualRetrievalChunker(client=client, model="claude-sonnet-5-5", max_concurrency=4)  # type: ignore[arg-type]

    result = await chunker.chunk([_make_budget(2)])

    assert call_order == ["COMP-0", "COMP-1"]
    assert len(result.chunks) == 2
    assert result.chunks[0].chunk_id == "BUD-1::COMP-0"
    assert result.chunks[0].text.startswith("Situating context for component.\n\n")
    assert result.chunks[0].metadata["generated_context"] == "Situating context for component."
    assert result.extra_api_calls == 2
    assert result.extra_cost_usd > 0.0


@pytest.mark.anyio
async def test_contextual_retrieval_falls_back_on_api_error() -> None:
    """
    GIVEN an AsyncAnthropic error on component enrichment
    WHEN ContextualRetrievalChunker.chunk() runs
    THEN it emits the un-enriched component text with empty generated_context.
    """
    client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError("anthropic unavailable")))
    )
    chunker = ContextualRetrievalChunker(client=client, model="claude-sonnet-5-5")  # type: ignore[arg-type]

    result = await chunker.chunk([_make_budget(1)])

    assert len(result.chunks) == 1
    assert result.chunks[0].text.startswith("[Project: Banking platform]")
    assert result.chunks[0].metadata["generated_context"] == ""
    assert result.extra_api_calls == 1
    assert result.extra_cost_usd == 0.0
