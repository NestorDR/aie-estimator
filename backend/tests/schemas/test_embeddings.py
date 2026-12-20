# tests/schemas/test_embeddings.py
"""
Unit tests for strict Pydantic v2 RAG embedding pipeline schemas.

Verifies valid payload deserialization (including the curated 17-budget sample
corpus), ``extra="forbid"`` rejection, closed literal domain enforcement, and
non-empty / non-negative field bounds offline.
"""

# --- Python Standard Library ---
import json
from pathlib import Path
from typing import Any, Final

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest

# --- App modules ---
from aie_estimator.schemas.embeddings import (
    BudgetComponent,
    Chunk,
    ClientMetadata,
    EmbeddingConflictResponse,
    EmbeddingIngestRequest,
    EmbeddingIngestResponse,
    HistoricalBudget,
)

_SAMPLE_BUDGETS_PATH: Final[Path] = Path(__file__).resolve().parents[2] / "data" / "samples" / "budgets_sample.json"
_VALID_COMPONENT: Final[dict[str, Any]] = {
    "component_id": "AUTH-001",
    "name": "OAuth 2.0 authentication backend",
    "description": "Authorization code flow with JWT sessions.",
    "tech_stack": ["python", "postgresql"],
    "estimated_hours": 120,
    "complexity": "high",
    "dependencies": [],
}


def _valid_budget_payload() -> dict[str, Any]:
    """Build a minimal valid ``HistoricalBudget`` dictionary for schema tests."""
    return {
        "budget_id": "BUD-2024-001",
        "client_metadata": {"name": "FintechCorp", "sector": "finance", "country": "ES"},
        "project_summary": "Mobile banking API with OAuth 2.0",
        "main_technology": "python_fastapi",
        "year": 2024,
        "total_estimated_hours": 120,
        "components": [_VALID_COMPONENT],
    }


def test_curated_sample_budgets_validate_cleanly() -> None:
    """
    GIVEN the curated 17-budget sample dataset under backend/data/samples/budgets_sample.json
    WHEN each record is validated into HistoricalBudget and wrapped in EmbeddingIngestRequest
    THEN all 17 budgets and all 60 components pass strict validation.
    """
    raw_budgets = json.loads(_SAMPLE_BUDGETS_PATH.read_text(encoding="utf-8"))
    requests = [
        EmbeddingIngestRequest(
            source_path=f"data/samples/{item['budget_id']}.json",
            content=HistoricalBudget.model_validate(item),
        )
        for item in raw_budgets
    ]

    assert len(requests) == 17
    assert sum(len(req.content.components) for req in requests) == 60
    assert all(req.document_type == "historical_budget" and req.strategy == "structural" for req in requests)


def test_embedding_ingest_and_conflict_responses_round_trip() -> None:
    """
    GIVEN valid EmbeddingIngestResponse and EmbeddingConflictResponse models
    WHEN instantiated with transactional metrics and conflict details
    THEN all fields serialize and retain expected values.
    """
    response = EmbeddingIngestResponse(
        document_id=42,
        chunks_created=17,
        embedding_dimension=1536,
        ingestion_time_ms=1240,
    )
    conflict = EmbeddingConflictResponse(detail="Document already ingested", document_id=42)

    assert response.model_dump() == {
        "document_id": 42,
        "chunks_created": 17,
        "embedding_dimension": 1536,
        "ingestion_time_ms": 1240,
    }
    assert conflict.model_dump() == {"detail": "Document already ingested", "document_id": 42}


@pytest.mark.parametrize(
    ("model_cls", "payload", "error_pattern"),
    [
        (
            ClientMetadata,
            {"name": "Acme", "sector": "finance", "country": "ES", "unexpected": True},
            r"Extra inputs are not permitted",
        ),
        (
            ClientMetadata,
            {"name": "Acme", "sector": "aerospace", "country": "ES"},
            r"Input should be",
        ),
        (
            BudgetComponent,
            {
                "component_id": "AUTH-001",
                "name": "Auth",
                "description": "JWT auth",
                "module": "   ",
                "estimated_hours": 40,
                "complexity": "low",
            },
            r"at least 1 character",
        ),
        (
            BudgetComponent,
            {
                "component_id": "AUTH-001",
                "name": "Auth",
                "description": "JWT auth",
                "estimated_hours": 40,
                "complexity": "extreme",
            },
            r"Input should be",
        ),
        (
            BudgetComponent,
            {
                "component_id": "AUTH-001",
                "name": "Auth",
                "description": "JWT auth",
                "estimated_hours": -5,
                "complexity": "low",
            },
            r"greater than or equal to 0",
        ),
        (
            HistoricalBudget,
            {**_valid_budget_payload(), "extra_field": "disallowed"},
            r"Extra inputs are not permitted",
        ),
        (
            HistoricalBudget,
            {**_valid_budget_payload(), "components": []},
            r"at least 1 item",
        ),
        (
            HistoricalBudget,
            {**_valid_budget_payload(), "year": 1999},
            r"greater than or equal to 2000",
        ),
        (
            HistoricalBudget,
            {**_valid_budget_payload(), "budget_id": "   "},
            r"at least 1 character",
        ),
        (
            HistoricalBudget,
            {**_valid_budget_payload(), "components": [_VALID_COMPONENT, _VALID_COMPONENT]},
            r"Duplicate component_id",
        ),
        (
            EmbeddingIngestRequest,
            {"source_path": "   ", "content": _valid_budget_payload()},
            r"at least 1 character",
        ),
        (
            EmbeddingIngestRequest,
            {"source_path": "data/budgets/b1.json", "document_type": "transcript", "content": _valid_budget_payload()},
            r"Input should be",
        ),
        (
            EmbeddingIngestRequest,
            {"source_path": "data/budgets/b1.json", "content": _valid_budget_payload(), "extra": True},
            r"Extra inputs are not permitted",
        ),
        (
            Chunk,
            {"chunk_id": "B::C", "text": "hello", "token_count": -1},
            r"greater than or equal to 0",
        ),
        (
            EmbeddingIngestResponse,
            {"document_id": 0, "chunks_created": 1, "embedding_dimension": 1536, "ingestion_time_ms": 10},
            r"greater than or equal to 1",
        ),
        (
            EmbeddingConflictResponse,
            {"detail": "   ", "document_id": 1},
            r"at least 1 character",
        ),
    ],
)
def test_schema_validation_rejects_invalid_payloads(
    model_cls: type[Any],
    payload: dict[str, Any],
    error_pattern: str,
) -> None:
    """
    GIVEN an invalid payload violating extra-field, literal-domain, min-length, or numeric bounds
    WHEN validated against its Pydantic schema
    THEN ValidationError is raised matching the expected constraint.
    """
    with pytest.raises(ValidationError, match=error_pattern):
        model_cls.model_validate(payload)


@pytest.mark.parametrize("sector", ["education", "government", "logistics", "media"])
def test_extended_sectors_and_optional_module_validate_cleanly(sector: str) -> None:
    """
    GIVEN one of the four extended sectors and a BudgetComponent with optional module
    WHEN HistoricalBudget validates the payload
    THEN validation succeeds and module whitespace is stripped.

    :param sector: Extended client sector literal under test.
    """
    payload = _valid_budget_payload()
    payload["client_metadata"]["sector"] = sector
    payload["components"] = [{**_VALID_COMPONENT, "module": "  Authentication & Access  "}]
    budget = HistoricalBudget.model_validate(payload)
    assert budget.client_metadata.sector == sector
    assert budget.components[0].module == "Authentication & Access"
