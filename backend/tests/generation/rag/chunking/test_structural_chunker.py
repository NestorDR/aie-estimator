# tests/generation/rag/chunking/test_structural_chunker.py
"""
Offline unit tests for ``Chunker`` protocol compliance and ``JSONStructuralChunker``.

Verifies 1:1 component-to-chunk cardinality, deterministic chunk IDs,
contextual parent headers, exact BPE ``token_count`` values, filterable
metadata, omission of ``client_metadata.name``, and homogeneous
``budget_chunking_completed`` structured logging.
"""

# --- Python Standard Library ---
import asyncio
import json
from pathlib import Path
from typing import Final

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest
import structlog

# --- App modules ---
from aie_estimator.schemas.embeddings import (
    BudgetComponent,
    ChunkingResult,
    ClientMetadata,
    EmbeddingIngestRequest,
    HistoricalBudget,
)
from aie_estimator.generation.rag.chunking.helpers import serialize_budget
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens

_SAMPLE_BUDGETS_PATH: Final[Path] = Path(__file__).resolve().parents[4] / "data" / "samples" / "budgets_sample.json"


def _make_budget(
    budget_id: str = "BUD-2024-001",
    client_name: str = "FintechCorp",
    component_ids: tuple[str, ...] = ("AUTH-001", "TXN-002"),
) -> HistoricalBudget:
    """Build a deterministic ``HistoricalBudget`` fixture with the given component IDs."""
    components = [
        BudgetComponent(
            component_id=component_id,
            name=f"Component {component_id}",
            description=f"Implementation details for {component_id}.",
            tech_stack=["python", "postgresql"],
            estimated_hours=80,
            complexity="high",
            dependencies=[],
        )
        for component_id in component_ids
    ]
    return HistoricalBudget(
        budget_id=budget_id,
        client_metadata=ClientMetadata(name=client_name, sector="finance", country="ES"),
        project_summary="Mobile banking API with OAuth 2.0",
        main_technology="python_fastapi",
        year=2024,
        total_estimated_hours=80 * len(components),
        components=components,
    )


@pytest.mark.parametrize(
    ("budgets", "expected_ids"),
    [
        ([], []),
        ([_make_budget("BUD-1", component_ids=("A-1",))], ["BUD-1::A-1"]),
        (
            [
                _make_budget("BUD-1", component_ids=("A-1", "A-2")),
                _make_budget("BUD-2", component_ids=("B-1",)),
            ],
            ["BUD-1::A-1", "BUD-1::A-2", "BUD-2::B-1"],
        ),
    ],
)
def test_structural_chunker_maps_components_one_to_one_in_order(
    budgets: list[HistoricalBudget],
    expected_ids: list[str],
) -> None:
    """
    GIVEN zero, one, or multiple HistoricalBudget records
    WHEN chunked via JSONStructuralChunker through the Chunker protocol
    THEN exactly one Chunk is emitted per component in input order with deterministic chunk_ids.
    """
    chunker: Chunker = JSONStructuralChunker()
    assert chunker.strategy_name == "structural"
    result = asyncio.run(chunker.chunk(budgets))

    assert isinstance(result, ChunkingResult)
    assert result.extra_api_calls == 0
    assert result.extra_cost_usd == 0.0
    assert result.latency_ms >= 0.0
    assert [chunk.chunk_id for chunk in result.chunks] == expected_ids
    # Repeatability check guarantees deterministic IDs and text across calls.
    assert result.chunks == asyncio.run(chunker.chunk(budgets)).chunks


def test_structural_chunker_renders_header_metadata_and_exact_tokens() -> None:
    """
    GIVEN a HistoricalBudget with one component
    WHEN chunked by JSONStructuralChunker
    THEN text contains parent context header and component body, metadata has the 8 filter keys,
    tech_stack is a distinct list copy, and token_count matches count_tokens(text).
    """
    budget = _make_budget(budget_id="BUD-2024-001", client_name="SecretBank SA", component_ids=("AUTH-001",))

    [chunk] = asyncio.run(JSONStructuralChunker().chunk([budget])).chunks

    assert chunk.chunk_id == "BUD-2024-001::AUTH-001"
    assert chunk.text.startswith(
        "[Project: Mobile banking API with OAuth 2.0]\n[Client sector: finance | Year: 2024 | Main tech: python_fastapi]\n\n"
    )
    assert "Component: Component AUTH-001" in chunk.text
    assert "Tech stack: python, postgresql" in chunk.text
    assert "Estimated hours: 80" in chunk.text
    assert chunk.token_count == count_tokens(chunk.text)
    assert chunk.metadata == {
        "budget_id": "BUD-2024-001",
        "component_id": "AUTH-001",
        "client_sector": "finance",
        "main_technology": "python_fastapi",
        "year": 2024,
        "complexity": "high",
        "estimated_hours": 80,
        "tech_stack": ["python", "postgresql"],
    }
    assert chunk.metadata["tech_stack"] is not budget.components[0].tech_stack


def test_structural_chunker_omits_client_name_and_emits_homogeneous_log() -> None:
    """
    GIVEN a HistoricalBudget with a distinct client_metadata.name
    WHEN chunked with structlog log capture active
    THEN client_metadata.name is absent from chunk text, metadata, and logs,
    and budget_chunking_completed carries strategy, budgets, chunks, tokens, and latency_ms.
    """
    client_name = "ConfidentialClientCorp"
    budget = _make_budget(budget_id="BUD-2024-009", client_name=client_name, component_ids=("API-001", "DB-002"))

    with structlog.testing.capture_logs() as captured:
        result = asyncio.run(JSONStructuralChunker().chunk([budget]))

    chunks = result.chunks
    for chunk in chunks:
        assert client_name not in chunk.text
        assert client_name not in json.dumps(chunk.metadata)

    completed_events = [event for event in captured if event.get("event") == "budget_chunking_completed"]
    assert len(completed_events) == 1
    log_record = completed_events[0]
    assert log_record["strategy"] == "structural"
    assert log_record["budgets"] == 1
    assert log_record["chunks"] == 2
    assert log_record["tokens"] == sum(chunk.token_count for chunk in chunks)
    assert isinstance(log_record["latency_ms"], float)
    assert client_name not in json.dumps(log_record)


def test_structural_chunker_processes_curated_sample_corpus() -> None:
    """
    GIVEN the curated 17-budget sample dataset under backend/data/samples/budgets_sample.json
    WHEN chunked with JSONStructuralChunker
    THEN all 60 components produce 60 unique chunks with positive token counts and no client names leaked.
    """
    raw_budgets = json.loads(_SAMPLE_BUDGETS_PATH.read_text(encoding="utf-8"))
    budgets = [HistoricalBudget.model_validate(item) for item in raw_budgets]

    chunks = asyncio.run(JSONStructuralChunker().chunk(budgets)).chunks

    assert len(chunks) == 60
    assert len({chunk.chunk_id for chunk in chunks}) == 60
    assert all(chunk.token_count > 0 for chunk in chunks)
    client_names = {budget.client_metadata.name for budget in budgets}
    for chunk in chunks:
        assert not any(name in chunk.text for name in client_names)
        assert "name" not in chunk.metadata


def test_serialize_budget_includes_all_components_and_omits_client_name() -> None:
    """
    GIVEN a HistoricalBudget with multiple components and a confidential client name
    WHEN serialize_budget is called
    THEN project summary, total hours, and every component are rendered without client_metadata.name.
    """
    budget = _make_budget(budget_id="BUD-2024-010", client_name="HiddenClient LLC", component_ids=("A-1", "B-2"))

    serialized = serialize_budget(budget)

    assert "Mobile banking API with OAuth 2.0" in serialized
    assert "Total hours: 160" in serialized
    assert "Component A-1" in serialized
    assert "Component B-2" in serialized
    assert "HiddenClient LLC" not in serialized


def test_chunking_result_is_frozen_and_request_validates_strategy() -> None:
    """
    GIVEN ChunkingResult and EmbeddingIngestRequest contracts
    WHEN mutating ChunkingResult or supplying an unsupported strategy
    THEN ValidationError is raised while valid strategies default to structural.
    """
    result = ChunkingResult()
    with pytest.raises(ValidationError):
        result.extra_api_calls = 1  # type: ignore[misc]

    budget = _make_budget()
    default_req = EmbeddingIngestRequest(source_path="data/budgets/b1.json", content=budget)
    assert default_req.strategy == "structural"

    with pytest.raises(ValidationError, match=r"Input should be"):
        EmbeddingIngestRequest(source_path="data/budgets/b1.json", content=budget, strategy="unknown")  # type: ignore[arg-type]


def test_structural_chunker_renders_optional_module_only_when_present() -> None:
    """
    GIVEN a HistoricalBudget component with module populated vs module=None
    WHEN chunked with JSONStructuralChunker
    THEN populated module renders 'Module: ...' and persists 'module' metadata while module=None omits both.
    """
    budget = HistoricalBudget(
        budget_id="BUD-MOD-1",
        client_metadata=ClientMetadata(name="EduOrg", sector="education", country="ES"),
        project_summary="University LMS portal",
        main_technology="django",
        year=2024,
        total_estimated_hours=100,
        components=[
            BudgetComponent(
                component_id="C-1",
                name="SSO Login",
                description="OAuth2 SSO flow.",
                module="Authentication & Access",
                tech_stack=["python", "django"],
                estimated_hours=60,
                complexity="medium",
            ),
            BudgetComponent(
                component_id="C-2",
                name="Grade Export",
                description="CSV export.",
                module=None,
                tech_stack=["python"],
                estimated_hours=40,
                complexity="low",
            ),
        ],
    )
    chunks = asyncio.run(JSONStructuralChunker().chunk([budget])).chunks

    assert "Module: Authentication & Access\n" in chunks[0].text
    assert chunks[0].metadata["module"] == "Authentication & Access"
    assert "Module:" not in chunks[1].text
    assert "module" not in chunks[1].metadata
