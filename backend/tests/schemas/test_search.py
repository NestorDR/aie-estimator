# tests/schemas/test_search.py
"""Unit tests for strict Pydantic v2 RAG semantic search schemas."""

# --- Python Standard Library ---
from typing import Any

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest

# --- App modules ---
from aie_estimator.schemas.embeddings import DOCUMENT_TYPES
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
    assert req.rerank is None
    assert req.transform is None
    assert req.routing is None
    assert req.temporal_decay is None
    assert req.distance_threshold is None
    assert req.max_chunks_per_document is None

    hybrid_req = SearchRequest.model_validate(
        {
            "query": "FHIR R4",
            "mode": "hybrid",
            "rerank": True,
            "transform": True,
            "routing": False,
            "temporal_decay": True,
            "filters": {"document_types": ["historical_budget", "meeting_transcript"], "tech_stack": ["python"]},
        }
    )
    assert hybrid_req.mode == "hybrid"
    assert hybrid_req.rerank is True
    assert hybrid_req.transform is True
    assert hybrid_req.routing is False
    assert hybrid_req.temporal_decay is True
    assert hybrid_req.filters is not None
    assert hybrid_req.filters.document_types == ["historical_budget", "meeting_transcript"]
    assert hybrid_req.filters.tech_stack == ["python"]
    assert DOCUMENT_TYPES == ("historical_budget", "meeting_transcript", "technical_doc")


@pytest.mark.parametrize(
    ("payload", "match_pattern"),
    [
        ({"query": ""}, r"at least 1 character"),
        ({"query": "   \t\n  "}, r"at least 1 character"),
        ({"query": "valid", "k": 0}, r"greater than or equal to 1"),
        ({"query": "valid", "k": -1}, r"greater than or equal to 1"),
        ({"query": "valid", "k": MAX_SEARCH_K + 1}, r"less than or equal to 50"),
        ({"query": "valid", "mode": "keyword"}, r"Input should be"),
        ({"query": "valid", "rerank": "maybe"}, r"valid boolean"),
        ({"query": "valid", "rerank": 123}, r"valid boolean"),
        ({"query": "valid", "transform": "expand"}, r"valid boolean"),
        ({"query": "valid", "transform": 123}, r"valid boolean"),
        ({"query": "valid", "routing": "auto"}, r"valid boolean"),
        ({"query": "valid", "routing": 1}, r"valid boolean"),
        ({"query": "valid", "temporal_decay": "recent"}, r"valid boolean"),
        ({"query": "valid", "temporal_decay": 1}, r"valid boolean"),
        ({"query": "valid", "reference_date": "2026-01-01"}, r"Extra inputs"),
        ({"query": "valid", "distance_threshold": -0.01}, r"greater than or equal to 0"),
        ({"query": "valid", "distance_threshold": 2.01}, r"less than or equal to 2"),
        ({"query": "valid", "max_chunks_per_document": 0}, r"greater than or equal to 1"),
        ({"query": "valid", "max_chunks_per_document": MAX_SEARCH_K + 1}, r"less than or equal to 50"),
        ({"query": "valid", "max_chunks_per_budget": 2}, r"Extra inputs"),
        ({"query": "valid", "collections": ["historical_budget"]}, r"Extra inputs"),
        ({"query": "valid", "k": 5, "extra_field": True}, r"Extra inputs"),
    ],
    ids=[
        "empty-query",
        "whitespace-query",
        "k-zero",
        "k-negative",
        "k-above-max",
        "unsupported-mode",
        "invalid-rerank-string",
        "invalid-rerank-int",
        "invalid-transform-string",
        "invalid-transform-int",
        "invalid-routing-string",
        "invalid-routing-int",
        "invalid-temporal-decay-string",
        "invalid-temporal-decay-int",
        "unexposed-reference-date-rejected",
        "distance-threshold-negative",
        "distance-threshold-above-max",
        "max-chunks-per-document-zero",
        "max-chunks-per-document-above-max",
        "legacy-max-chunks-per-budget-rejected",
        "removed-collections-field",
        "extra-field",
    ],
)
def test_search_request_rejects_invalid_inputs(payload: dict[str, Any], match_pattern: str) -> None:
    """
    GIVEN an invalid SearchRequest payload (blank query, out-of-bounds k/threshold/cap, or unknown field)
    WHEN SearchRequest validates the payload
    THEN ValidationError is raised matching the expected constraint keyword.

    :param payload: Invalid request dictionary.
    :param match_pattern: Regex matching the expected validation failure.
    """
    with pytest.raises(ValidationError, match=match_pattern):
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
            "document_type": "historical_budget",
            "distance": 0.125,
            "metadata": {"strategy": "structural"},
            "source_path": "budgets/bud-1.json",
            "document_metadata": {"budget_id": "BUD-1", "country": "ES", "total_estimated_hours": 320},
        }
    )
    fts_only_result = SearchResult.model_validate(
        {
            "chunk_id": 11,
            "document_id": 3,
            "chunk_type": "budget_component",
            "content": "HL7 FHIR R4 mapping",
            "document_type": "meeting_transcript",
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
        embedding_time_ms=15,
        db_time_ms=27,
        low_confidence=False,
        results=[result, fts_only_result],
    )
    assert response.mode == "hybrid"
    assert response.routing_level == "none"
    assert response.document_types_searched == []
    assert response.routing_reason == ""
    assert response.routing_time_ms == 0
    assert response.transform_technique_used == "passthrough"
    assert response.sub_queries == []
    assert response.transform_time_ms == 0
    assert response.embedding_time_ms == 15
    assert response.db_time_ms == 27
    assert response.reranked is False
    assert response.rerank_time_ms == 0
    assert response.temporal_decay_applied is False
    assert response.filtered_candidates is None
    assert response.low_confidence is False
    assert response.results[0].chunk_id == 10
    assert response.results[0].document_type == "historical_budget"
    assert response.results[0].score is None
    assert response.results[0].rerank_score is None
    assert response.results[0].final_score is None
    assert response.results[0].source_path == "budgets/bud-1.json"
    assert response.results[0].document_metadata["budget_id"] == "BUD-1"
    assert response.results[1].distance is None
    assert response.results[1].document_type == "meeting_transcript"
    assert response.results[1].score == pytest.approx(0.016393)
    assert response.results[1].rerank_score is None
    assert response.results[1].final_score is None
    assert response.results[1].source_path is None
    assert response.results[1].document_metadata == {}

    reranked_result = SearchResult.model_validate(
        {
            "chunk_id": 12,
            "document_id": 4,
            "chunk_type": "budget_component",
            "content": "Cross-encoder reranked hit",
            "document_type": "historical_budget",
            "distance": 0.2,
            "score": 0.03,
            "rerank_score": 4.25,
            "final_score": 0.91,
        }
    )
    assert reranked_result.rerank_score == pytest.approx(4.25)
    assert reranked_result.final_score == pytest.approx(0.91)

    with pytest.raises(ValidationError, match=r"greater than or equal to 0"):
        SearchResponse(query="OAuth2", k=5, search_time_ms=10, rerank_time_ms=-1)

    with pytest.raises(ValidationError, match=r"greater than or equal to 0"):
        SearchResponse(query="OAuth2", k=5, search_time_ms=10, routing_time_ms=-1)

    with pytest.raises(ValidationError, match=r"Extra inputs"):
        SearchResult.model_validate(
            {
                "chunk_id": 10,
                "document_id": 2,
                "chunk_type": "budget_component",
                "content": "FastAPI OAuth2 service",
                "document_type": "historical_budget",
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
                "document_types": ["historical_budget"],
                "chunk_types": ["  budget_component  ", "budget_segment"],
                "client_sectors": ["finance", "healthcare"],
                "complexity": "high",
                "country": "  ES  ",
                "main_technology": " Python ",
                "tech_stack": [" python ", "postgresql"],
                "year_min": 2022,
                "year_max": 2025,
            },
        }
    )
    assert req.filters is not None
    assert req.filters.document_types == ["historical_budget"]
    assert req.filters.chunk_types == ["budget_component", "budget_segment"]
    assert req.filters.client_sectors == ["finance", "healthcare"]
    assert req.filters.complexity == "high"
    assert req.filters.country == "ES"
    assert req.filters.main_technology == "Python"
    assert req.filters.tech_stack == ["python", "postgresql"]
    assert req.filters.active_field_names() == (
        "chunk_types",
        "client_sectors",
        "complexity",
        "country",
        "document_types",
        "main_technology",
        "tech_stack",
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
        ({"client_sector": "finance"}, r"Extra inputs"),
        ({"chunk_type": "budget_component"}, r"Extra inputs"),
        ({"document_type": "historical_budget"}, r"Extra inputs"),
        ({"document_types": []}, r"at least 1 item"),
        ({"document_types": ["historical_budget", "unknown_type"]}, r"Input should be"),
        ({"main_technology": ""}, r"at least 1 character"),
        ({"year_min": 1999}, r"greater than or equal to 2000"),
        ({"year_max": 2101}, r"less than or equal to 2100"),
        ({"year_min": 2025, "year_max": 2024}, r"year_min must be less than or equal"),
        ({"client_sectors": []}, r"at least 1 item"),
        ({"client_sectors": ["gaming"]}, r"Input should be"),
        ({"chunk_types": []}, r"at least 1 item"),
        ({"chunk_types": ["budget_component", "   "]}, r"chunk_types entries cannot be empty"),
        ({"tech_stack": []}, r"at least 1 item"),
        ({"tech_stack": ["python", "   "]}, r"tech_stack entries cannot be empty"),
        ({"complexity": "extreme"}, r"Input should be"),
        ({"country": "   "}, r"at least 1 character"),
    ],
    ids=[
        "unknown-filter-field",
        "removed-year-field",
        "removed-singular-client-sector",
        "removed-singular-chunk-type",
        "removed-singular-document-type",
        "empty-document-types",
        "blank-document-types-entry",
        "empty-main-technology",
        "year-min-below-bound",
        "year-max-above-bound",
        "inverted-year-range",
        "empty-client-sectors",
        "invalid-client-sectors-literal",
        "empty-chunk-types",
        "blank-chunk-types-entry",
        "empty-tech-stack",
        "blank-tech-stack-entry",
        "invalid-complexity-literal",
        "blank-country",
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
