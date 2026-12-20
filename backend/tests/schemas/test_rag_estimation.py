# tests/schemas/test_rag_estimation.py
"""Unit tests for strict Pydantic v2 grounded RAG estimation schemas."""

# --- Python Standard Library ---
from typing import Any

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest

# --- App modules ---
from aie_estimator.schemas.rag_estimation import (
    AssembleResult,
    Assumption,
    Estimate,
    EstimateFromTranscriptRequest,
    SourceCitation,
    TaskItem,
    WorkModule,
)
from aie_estimator.schemas.search import SearchResult


def _valid_estimate_payload() -> dict[str, Any]:
    """
    Return a valid hours-based Estimate payload dictionary for boundary tests.

    :return: Dictionary matching ``Estimate`` schema requirements.
    """
    return {
        "total_estimated_hours": 120,
        "duration_weeks": 4,
        "modules": [
            {
                "name": "Authentication",
                "description": "OAuth2 and RBAC setup",
                "tasks": [
                    {
                        "name": "SSO Integration",
                        "description": "Configure OAuth2 client flow",
                        "estimated_hours": 40,
                        "sources": [12],
                    },
                    {
                        "name": "Role Guards",
                        "estimated_hours": 80,
                        "sources": [12, 19],
                    },
                ],
            }
        ],
        "sources": [
            {
                "source_id": 12,
                "relevance": "high",
                "used_for": "Baseline OAuth2 auth effort",
            },
            {
                "source_id": 19,
                "relevance": "medium",
                "used_for": "RBAC policy enforcement sizing",
            },
        ],
        "assumptions": [
            {
                "description": "Loyalty points engine excluded from historical references.",
                "impact": "high",
                "rationale": "No loyalty budget chunks matched retrieval.",
            }
        ],
        "confidence": "medium",
        "reasoning": "Derived from chunks 12 and 19 with explicit loyalty assumption.",
        "insufficient_context_explanation": None,
    }


def test_estimate_valid_payload_and_whitespace_stripping() -> None:
    """
    GIVEN a valid hours-based Estimate payload with surrounding whitespace
    WHEN Estimate.model_validate validates the payload
    THEN all fields validate cleanly with stripped strings and preserved hours and citations.
    """
    payload = _valid_estimate_payload()
    payload["reasoning"] = "  Derived from chunks 12 and 19.  "
    payload["modules"][0]["name"] = "  Authentication  "

    estimate = Estimate.model_validate(payload)

    assert estimate.total_estimated_hours == 120
    assert estimate.duration_weeks == 4
    assert estimate.modules[0].name == "Authentication"
    assert estimate.modules[0].tasks[0].estimated_hours == 40
    assert estimate.modules[0].tasks[0].sources == [12]
    assert estimate.sources[0].source_id == 12
    assert estimate.assumptions[0].impact == "high"
    assert estimate.confidence == "medium"
    assert estimate.reasoning == "Derived from chunks 12 and 19."
    assert estimate.insufficient_context_explanation is None


def test_estimate_insufficient_defaults() -> None:
    """
    GIVEN a minimal insufficient Estimate payload
    WHEN Estimate.model_validate validates the payload
    THEN nullable totals default to None and collections default to empty lists.
    """
    estimate = Estimate.model_validate(
        {
            "confidence": "insufficient",
            "reasoning": "No historical budgets crossed the relevance threshold.",
            "insufficient_context_explanation": "Zero relevant chunks retrieved.",
        }
    )
    assert estimate.total_estimated_hours is None
    assert estimate.duration_weeks is None
    assert estimate.modules == []
    assert estimate.sources == []
    assert estimate.assumptions == []
    assert estimate.insufficient_context_explanation == "Zero relevant chunks retrieved."


@pytest.mark.parametrize(
    ("overrides", "match_pattern"),
    [
        ({"extra_key": "nope"}, r"Extra inputs are not permitted"),
        ({"total_estimated_hours": 0}, r"greater than or equal to 1"),
        ({"duration_weeks": 0}, r"greater than or equal to 1"),
        ({"confidence": "certain"}, r"Input should be"),
        ({"reasoning": "   "}, r"at least 1 character"),
    ],
    ids=[
        "extra_field",
        "zero_total_hours",
        "zero_duration_weeks",
        "invalid_confidence",
        "blank_reasoning",
    ],
)
def test_estimate_rejects_invalid_inputs(
    overrides: dict[str, Any],
    match_pattern: str,
) -> None:
    """
    GIVEN an invalid Estimate payload
    WHEN Estimate.model_validate validates the payload
    THEN ValidationError is raised matching concise boundary error keywords.

    :param overrides: Field overrides applied to a valid Estimate payload.
    :param match_pattern: Regex matching expected Pydantic validation keywords.
    """
    payload = {**_valid_estimate_payload(), **overrides}
    with pytest.raises(ValidationError, match=match_pattern):
        Estimate.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload", "match_pattern"),
    [
        (SourceCitation, {"source_id": 0, "relevance": "high", "used_for": "Auth"}, r"greater than or equal to 1"),
        (SourceCitation, {"source_id": 1, "relevance": "invalid", "used_for": "Auth"}, r"Input should be"),
        (SourceCitation, {"source_id": 1, "relevance": "high", "used_for": ""}, r"at least 1 character"),
        (SourceCitation, {"source_id": 1, "relevance": "high", "used_for": "Auth", "extra": 1}, r"Extra inputs"),
        (Assumption, {"description": "", "impact": "low", "rationale": "Missing"}, r"at least 1 character"),
        (Assumption, {"description": "Scope", "impact": "critical", "rationale": "Missing"}, r"Input should be"),
        (TaskItem, {"name": "", "estimated_hours": 10}, r"at least 1 character"),
        (TaskItem, {"name": "API", "estimated_hours": -1}, r"greater than or equal to 0"),
        (WorkModule, {"name": "", "tasks": []}, r"at least 1 character"),
        (
            AssembleResult,
            {"context_block": "", "kept_chunks": [], "dropped_count": -1, "token_count": 0},
            r"greater than or equal to 0",
        ),
        (
            AssembleResult,
            {"context_block": "", "kept_chunks": [], "dropped_count": 0, "token_count": -1},
            r"greater than or equal to 0",
        ),
        (
            AssembleResult,
            {"context_block": "", "kept_chunks": [], "dropped_count": 0, "token_count": 0, "extra": True},
            r"Extra inputs",
        ),
    ],
    ids=[
        "citation_source_id_zero",
        "citation_invalid_relevance",
        "citation_empty_used_for",
        "citation_extra_field",
        "assumption_empty_description",
        "assumption_invalid_impact",
        "task_empty_name",
        "task_negative_hours",
        "module_empty_name",
        "assemble_negative_dropped",
        "assemble_negative_tokens",
        "assemble_extra_field",
    ],
)
def test_nested_rag_estimation_models_reject_invalid_inputs(
    model_cls: type[Any],
    payload: dict[str, Any],
    match_pattern: str,
) -> None:
    """
    GIVEN invalid payloads for nested RAG estimation models and AssembleResult
    WHEN model_validate is called
    THEN ValidationError is raised matching concise boundary keywords.

    :param model_cls: Target Pydantic schema class.
    :param payload: Invalid payload dictionary.
    :param match_pattern: Regex matching expected Pydantic validation keywords.
    """
    with pytest.raises(ValidationError, match=match_pattern):
        model_cls.model_validate(payload)


def test_assemble_result_preserves_kept_chunks_and_counts() -> None:
    """
    GIVEN valid context assembly outputs with SearchResult chunks
    WHEN AssembleResult validates the payload
    THEN context_block, kept_chunks, dropped_count, and token_count are preserved.
    """
    chunk = SearchResult(
        chunk_id=7,
        document_id=2,
        chunk_type="budget_component",
        document_type="historical_budget",
        content="OAuth2 gateway",
        distance=0.18,
    )
    result = AssembleResult(
        context_block='<source id="7" document_id="2" chunk_type="budget_component">OAuth2 gateway</source>',
        kept_chunks=[chunk],
        dropped_count=1,
        token_count=24,
    )
    assert result.kept_chunks == [chunk]
    assert result.dropped_count == 1
    assert result.token_count == 24


def test_estimate_from_transcript_request_defaults_and_whitespace_stripping() -> None:
    """
    GIVEN a minimal transcript payload with surrounding whitespace
    WHEN EstimateFromTranscriptRequest validates the payload
    THEN defaults populate k=5 and mode='vector' with whitespace stripped.
    """
    request = EstimateFromTranscriptRequest.model_validate(
        {
            "transcript": "  Need an OAuth2 customer portal.  ",
            "idempotency_key": "  req-abc-123  ",
        }
    )
    assert request.transcript == "Need an OAuth2 customer portal."
    assert request.idempotency_key == "req-abc-123"
    assert request.k == 5
    assert request.mode == "vector"


@pytest.mark.parametrize(
    ("payload", "match_pattern"),
    [
        ({"transcript": ""}, r"at least 1 character"),
        ({"transcript": "   "}, r"at least 1 character"),
        ({"transcript": "Valid project", "idempotency_key": ""}, r"at least 1 character"),
        ({"transcript": "Valid project", "idempotency_key": "   "}, r"at least 1 character"),
        ({"transcript": "Valid project", "idempotency_key": "x" * 129}, r"at most 128 characters"),
        ({"transcript": "Valid project", "idempotency_key": "req with space"}, r"should match pattern"),
        ({"transcript": "Valid project", "idempotency_key": "req:colon"}, r"should match pattern"),
        ({"transcript": "Valid project", "idempotency_key": "req\nctrl"}, r"should match pattern"),
        ({"transcript": "Valid project", "k": 0}, r"greater than or equal to 1"),
        ({"transcript": "Valid project", "k": 21}, r"less than or equal to 20"),
        ({"transcript": "Valid project", "mode": "keyword"}, r"Input should be"),
        ({"transcript": "Valid project", "unknown_field": True}, r"Extra inputs are not permitted"),
    ],
    ids=[
        "empty_transcript",
        "whitespace_transcript",
        "empty_idempotency_key",
        "whitespace_idempotency_key",
        "oversized_idempotency_key",
        "space_in_idempotency_key",
        "colon_in_idempotency_key",
        "control_char_in_idempotency_key",
        "k_below_min",
        "k_above_max",
        "unsupported_mode",
        "extra_field",
    ],
)
def test_estimate_from_transcript_request_rejects_invalid_inputs(
    payload: dict[str, Any],
    match_pattern: str,
) -> None:
    """
    GIVEN an invalid EstimateFromTranscriptRequest payload
    WHEN model_validate is called
    THEN ValidationError is raised matching concise boundary keywords.

    :param payload: Invalid request payload dictionary.
    :param match_pattern: Regex matching expected Pydantic validation keywords.
    """
    with pytest.raises(ValidationError, match=match_pattern):
        EstimateFromTranscriptRequest.model_validate(payload)
