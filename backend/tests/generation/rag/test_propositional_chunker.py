# tests/generation/rag/test_propositional_chunker.py
"""Offline unit tests for PropositionalChunker."""

# --- Python Standard Library ---
import asyncio
from typing import Any
from unittest.mock import AsyncMock

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.domain.schemas.embeddings import BudgetComponent, ClientMetadata, HistoricalBudget
from aie_estimator.generation.rag.chunking.strategies.propositional import PropositionalChunker, _Propositions


def _make_budget(component_count: int = 2) -> HistoricalBudget:
    components = [
        BudgetComponent(
            component_id=f"COMP-{idx}",
            name=f"Module {idx}",
            description=f"Implements module {idx}.",
            tech_stack=["FastAPI"],
            estimated_hours=20,
            complexity="low",
        )
        for idx in range(component_count)
    ]
    return HistoricalBudget(
        budget_id="BUD-1",
        client_metadata=ClientMetadata(name="Secret Client", sector="finance", country="ES"),
        project_summary="Core banking API",
        main_technology="Python",
        year=2025,
        total_estimated_hours=40,
        components=components,
    )


@pytest.mark.anyio
async def test_propositional_chunker_emits_ordered_propositions_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN a budget with components and an LLM returning atomic propositions
    WHEN PropositionalChunker.chunk() runs
    THEN it emits ordered ::prop{j} chunks and sums extra_api_calls and extra_cost_usd.
    """
    mock_call = AsyncMock(
        return_value={
            "result": _Propositions(propositions=["Fact A.", "Fact B."]),
            "cost_usd": 0.0005,
        }
    )
    monkeypatch.setattr("aie_estimator.generation.rag.chunking.strategies.propositional.call_llm", mock_call)

    result = await PropositionalChunker(model="reasoner-fast", max_concurrency=2).chunk([_make_budget(2)])

    assert len(result.chunks) == 4
    assert [c.chunk_id for c in result.chunks] == [
        "BUD-1::COMP-0::prop0",
        "BUD-1::COMP-0::prop1",
        "BUD-1::COMP-1::prop0",
        "BUD-1::COMP-1::prop1",
    ]
    assert result.chunks[0].metadata["proposition"] == 0
    assert result.chunks[1].metadata["proposition"] == 1
    assert result.extra_api_calls == 2
    assert result.extra_cost_usd == 0.001


@pytest.mark.anyio
async def test_propositional_chunker_falls_back_on_error_and_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN an LLM failure on component 0 and empty propositions on component 1
    WHEN PropositionalChunker.chunk() runs
    THEN both components fall back to their rendered component text without dropping content.
    """
    responses: list[Any] = [
        LLMProviderError("provider timeout"),
        {"result": _Propositions(propositions=[]), "cost_usd": 0.0002},
    ]

    async def fake_call_llm(**_kwargs: Any) -> dict[str, Any]:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr("aie_estimator.generation.rag.chunking.strategies.propositional.call_llm", fake_call_llm)

    result = await PropositionalChunker(model="reasoner-fast", max_concurrency=1).chunk([_make_budget(2)])

    assert len(result.chunks) == 2
    assert result.chunks[0].chunk_id == "BUD-1::COMP-0::prop0"
    assert "Component: Module 0" in result.chunks[0].text
    assert result.chunks[1].chunk_id == "BUD-1::COMP-1::prop0"
    assert "Component: Module 1" in result.chunks[1].text
    assert all("Secret Client" not in chunk.text for chunk in result.chunks)
    assert result.extra_api_calls == 2
    assert result.extra_cost_usd == 0.0002


@pytest.mark.anyio
async def test_propositional_chunker_respects_semaphore_concurrency_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN max_concurrency=2 and 5 components
    WHEN PropositionalChunker.chunk() runs
    THEN in-flight LLM calls never exceed 2.
    """
    in_flight = 0
    peak_in_flight = 0

    async def fake_call_llm(**_kwargs: Any) -> dict[str, Any]:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return {"result": _Propositions(propositions=["Atomic fact."]), "cost_usd": 0.0001}

    monkeypatch.setattr("aie_estimator.generation.rag.chunking.strategies.propositional.call_llm", fake_call_llm)

    result = await PropositionalChunker(model="reasoner-fast", max_concurrency=2).chunk([_make_budget(5)])

    assert peak_in_flight <= 2
    assert len(result.chunks) == 5
