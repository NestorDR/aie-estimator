# tests/schemas/test_search.py
"""Unit tests for strict Pydantic v2 RAG semantic search schemas."""

# --- Python Standard Library ---
from typing import Any

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest

# --- App modules ---
from aie_estimator.schemas.search import (
    DEFAULT_SEARCH_K,
    MAX_SEARCH_K,
    SearchFilters,
    SearchRequest,
    SearchResponse,
    SearchResult,
)


def test_search_request_defaults_and_whitespace_stripping() -> None:
    """
    GIVEN a valid SearchRequest payload with surrounding whitespace and omitted k/mode
    WHEN SearchRequest validates the payload
    THEN query is stripped, k defaults to DEFAULT_SEARCH_K, and mode defaults to 'vector'.
    """
    req = SearchRequest.model_validate({"query": "  OAuth2 API authentication  "})
    assert req.query == "OAuth2 API authentication"
    assert req.k == DEFAULT_SEARCH_K
    assert req.mode == "vector"

    hybrid_req = SearchRequest.model_validate({"query": "FHIR R4", "mode": "hybrid"})
    assert hybrid_req.mode == "hybrid"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   \t\n  "},
        {"query": "valid", "k": 0},
        {"query": "valid", "k": -1},
        {"query": "valid", "k": MAX_SEARCH_K + 1},
        {"query": "valid", "mode": "keyword"},
        {"query": "valid", "k": 5, "extra_field": True},
    ],
    ids=[
        "empty-query",
        "whitespace-query",
        "k-zero",
        "k-negative",
        "k-above-max",
        "unsupported-mode",
        "extra-field",
    ],
)
def test_search_request_rejects_invalid_inputs(payload: dict[str, Any]) -> None:
    """
    GIVEN an invalid SearchRequest payload (blank query, out-of-bounds k, or unknown field)
    WHEN SearchRequest validates the payload
    THEN ValidationError is raised.

    :param payload: Invalid request dictionary.
    """
    with pytest.raises(ValidationError):
        SearchRequest.model_validate(payload)


def test_search_response_and_result_forbid_extra_fields() -> None:
    """
    GIVEN valid SearchResult and SearchResponse payloads and one with an unknown field
    WHEN validated by Pydantic
    THEN valid payloads succeed and extra fields raise ValidationError.
    """
    result = SearchResult.model_validate(
        {
            "chunk_id": 10,
            "document_id": 2,
            "chunk_type": "budget_component",
            "content": "FastAPI OAuth2 service",
            "distance": 0.125,
            "metadata": {"strategy": "structural"},
        }
    )
    fts_only_result = SearchResult.model_validate(
        {
            "chunk_id": 11,
            "document_id": 3,
            "chunk_type": "budget_component",
            "content": "HL7 FHIR R4 mapping",
            "distance": None,
            "score": 0.016393,
            "metadata": {},
        }
    )
    response = SearchResponse(
        query="OAuth2 service",
        k=5,
        mode="hybrid",
        search_time_ms=42,
        results=[result, fts_only_result],
    )
    assert response.mode == "hybrid"
    assert response.results[0].chunk_id == 10
    assert response.results[0].score is None
    assert response.results[1].distance is None
    assert response.results[1].score == pytest.approx(0.016393)

    with pytest.raises(ValidationError):
        SearchResult.model_validate(
            {
                "chunk_id": 10,
                "document_id": 2,
                "chunk_type": "budget_component",
                "content": "FastAPI OAuth2 service",
                "distance": 0.125,
                "unexpected": "nope",
            }
        )


def test_search_filters_valid_stripping_and_active_field_names() -> None:
    """
    GIVEN a SearchRequest with all SearchFilters fields and surrounding whitespace
    WHEN SearchRequest validates the payload
    THEN strings are stripped, filters populate cleanly, and active_field_names returns sorted active fields.
    """
    req = SearchRequest.model_validate(
        {
            "query": "API authentication",
            "filters": {
                "document_type": "  historical_budget  ",
                "chunk_type": " budget_component ",
                "client_sector": "finance",
                "main_technology": " Python ",
                "year_min": 2022,
                "year_max": 2025,
            },
        }
    )
    assert req.filters is not None
    assert req.filters.document_type == "historical_budget"
    assert req.filters.chunk_type == "budget_component"
    assert req.filters.main_technology == "Python"
    assert req.filters.active_field_names() == (
        "chunk_type",
        "client_sector",
        "document_type",
        "main_technology",
        "year_max",
        "year_min",
    )


def test_search_filters_empty_object_and_exact_year_bounds() -> None:
    """
    GIVEN a SearchRequest with filters={} or equal year_min/year_max bounds
    WHEN validated by Pydantic
    THEN empty filters yield no active fields and equal year bounds validate cleanly.
    """
    empty_req = SearchRequest.model_validate({"query": "OAuth2", "filters": {}})
    assert empty_req.filters is not None
    assert empty_req.filters.active_field_names() == ()

    exact_year = SearchFilters.model_validate({"year_min": 2024, "year_max": 2024})
    assert exact_year.active_field_names() == ("year_max", "year_min")


@pytest.mark.parametrize(
    ("filter_payload", "match_pattern"),
    [
        ({"unknown": "value"}, r"Extra inputs"),
        ({"year": 2024}, r"Extra inputs"),
        ({"client_sector": "gaming"}, r"Input should be"),
        ({"document_type": "   "}, r"at least 1 character"),
        ({"chunk_type": ""}, r"at least 1 character"),
        ({"main_technology": ""}, r"at least 1 character"),
        ({"year_min": 1999}, r"greater than or equal to 2000"),
        ({"year_max": 2101}, r"less than or equal to 2100"),
        ({"year_min": 2025, "year_max": 2024}, r"year_min must be less than or equal"),
    ],
    ids=[
        "unknown-filter-field",
        "removed-year-field",
        "invalid-sector-literal",
        "blank-document-type",
        "empty-chunk-type",
        "empty-main-technology",
        "year-min-below-bound",
        "year-max-above-bound",
        "inverted-year-range",
    ],
)
def test_search_filters_rejects_invalid_and_contradictory_inputs(
    filter_payload: dict[str, Any],
    match_pattern: str,
) -> None:
    """
    GIVEN invalid or contradictory SearchFilters payloads
    WHEN SearchFilters validates the payload
    THEN ValidationError is raised with a matching constraint message.

    :param filter_payload: Invalid filter dictionary.
    :param match_pattern: Regex matching the expected validation failure.
    """
    with pytest.raises(ValidationError, match=match_pattern):
        SearchFilters.model_validate(filter_payload)
