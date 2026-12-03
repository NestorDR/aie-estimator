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
    SearchRequest,
    SearchResponse,
    SearchResult,
)


def test_search_request_defaults_and_whitespace_stripping() -> None:
    """
    GIVEN a valid SearchRequest payload with surrounding whitespace and omitted k
    WHEN SearchRequest validates the payload
    THEN query is stripped and k defaults to DEFAULT_SEARCH_K.
    """
    req = SearchRequest.model_validate({"query": "  OAuth2 API authentication  "})
    assert req.query == "OAuth2 API authentication"
    assert req.k == DEFAULT_SEARCH_K


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   \t\n  "},
        {"query": "valid", "k": 0},
        {"query": "valid", "k": -1},
        {"query": "valid", "k": MAX_SEARCH_K + 1},
        {"query": "valid", "k": 5, "extra_field": True},
    ],
    ids=["empty-query", "whitespace-query", "k-zero", "k-negative", "k-above-max", "extra-field"],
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
    response = SearchResponse(
        query="OAuth2 service",
        k=5,
        search_time_ms=42,
        results=[result],
    )
    assert response.results[0].chunk_id == 10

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
