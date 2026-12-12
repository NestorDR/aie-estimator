# tests/schemas/test_query_reformulation.py
"""Unit tests for strict Pydantic v2 RAG query reformulation schemas."""

# --- Python Standard Library ---
from typing import Any

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest

# --- App modules ---
from aie_estimator.schemas.query_reformulation import (
    MAX_QUERY_CAPABILITIES,
    EstimationQuery,
    ReformulationResult,
)
from aie_estimator.schemas.search import SearchFilters


def test_estimation_query_defaults_and_whitespace_stripping() -> None:
    """
    GIVEN a minimal valid EstimationQuery payload with surrounding whitespace
    WHEN EstimationQuery validates the payload
    THEN function is stripped, optional collections default to empty lists, nullable fields default to None, and scale defaults to 'unknown'.
    """
    query = EstimationQuery.model_validate({"function": "  B2B SaaS invoicing portal  "})
    assert query.function == "B2B SaaS invoicing portal"
    assert query.capabilities == []
    assert query.technologies == []
    assert query.sector is None
    assert query.scale == "unknown"
    assert query.country is None
    assert query.regulations == []
    assert query.constraints == []


def test_estimation_query_preserves_full_grounded_fields() -> None:
    """
    GIVEN a fully populated EstimationQuery payload
    WHEN EstimationQuery validates the payload
    THEN all grounded fields are stripped and preserved accurately.
    """
    query = EstimationQuery.model_validate(
        {
            "function": "  Telemedicine patient portal  ",
            "capabilities": [" video consultation ", "electronic prescriptions"],
            "technologies": ["Python FastAPI", "PostgreSQL"],
            "sector": "  healthcare  ",
            "scale": "medium",
            "country": "  ES  ",
            "regulations": ["GDPR", "HIPAA"],
            "constraints": ["12 weeks deadline"],
        }
    )
    assert query.function == "Telemedicine patient portal"
    assert query.capabilities == ["video consultation", "electronic prescriptions"]
    assert query.technologies == ["Python FastAPI", "PostgreSQL"]
    assert query.sector == "healthcare"
    assert query.scale == "medium"
    assert query.country == "ES"
    assert query.regulations == ["GDPR", "HIPAA"]
    assert query.constraints == ["12 weeks deadline"]


@pytest.mark.parametrize(
    ("payload", "match_pattern"),
    [
        ({"function": ""}, r"at least 1 character"),
        ({"function": "   \t\n  "}, r"at least 1 character"),
        ({"function": "Valid system", "unexpected": True}, r"Extra inputs are not permitted"),
        (
            {
                "function": "Valid system",
                "capabilities": [f"capability {i}" for i in range(MAX_QUERY_CAPABILITIES + 1)],
            },
            r"at most 8 items",
        ),
        ({"function": "Valid system", "scale": "enterprise"}, r"Input should be"),
    ],
    ids=[
        "empty_function",
        "whitespace_function",
        "extra_field",
        "too_many_capabilities",
        "invalid_scale",
    ],
)
def test_estimation_query_rejects_invalid_inputs(
    payload: dict[str, Any],
    match_pattern: str,
) -> None:
    """
    GIVEN an invalid EstimationQuery payload (blank function, extra field, >8 capabilities, or invalid scale)
    WHEN EstimationQuery validates the payload
    THEN ValidationError is raised matching concise error keywords.

    :param payload: Invalid payload dictionary.
    :param match_pattern: Concise regex matching expected validation error keywords.
    """
    with pytest.raises(ValidationError, match=match_pattern):
        EstimationQuery.model_validate(payload)


def test_reformulation_result_valid_defaults_and_fields() -> None:
    """
    GIVEN valid ReformulationResult data
    WHEN validated by Pydantic
    THEN defaults and populated fields are preserved accurately.
    """
    query = EstimationQuery(function="E-commerce checkout API", sector="ecommerce")
    result = ReformulationResult(
        query=query,
        search_text="E-commerce checkout API ecommerce",
        sub_queries=["E-commerce checkout API ecommerce"],
        filters=SearchFilters(client_sectors=["ecommerce"]),
        model="gpt-5-mini",
        cost_usd=0.0004,
    )
    assert result.used_fallback is False
    assert result.filters == SearchFilters(client_sectors=["ecommerce"])
    assert result.cost_usd == pytest.approx(0.0004)


@pytest.mark.parametrize(
    ("overrides", "match_pattern"),
    [
        ({"extra_key": "nope"}, r"Extra inputs are not permitted"),
        ({"sub_queries": []}, r"at least 1 item"),
        ({"cost_usd": -0.01}, r"greater than or equal to 0"),
    ],
    ids=["extra_field", "empty_sub_queries", "negative_cost"],
)
def test_reformulation_result_rejects_invalid_inputs(
    overrides: dict[str, Any],
    match_pattern: str,
) -> None:
    """
    GIVEN an invalid ReformulationResult payload (extra field, empty sub_queries, or negative cost)
    WHEN ReformulationResult validates the payload
    THEN ValidationError is raised matching concise error keywords.

    :param overrides: Field overrides applied to a base valid payload.
    :param match_pattern: Concise regex matching expected validation error keywords.
    """
    payload: dict[str, Any] = {
        "query": EstimationQuery(function="E-commerce checkout API"),
        "search_text": "Valid",
        "sub_queries": ["Valid"],
        **overrides,
    }
    with pytest.raises(ValidationError, match=match_pattern):
        ReformulationResult.model_validate(payload)
