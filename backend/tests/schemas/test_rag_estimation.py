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
    CitationReport,
    Estimate,
    EstimateFromTranscriptRequest,
    LineCitation,
    SourceCitation,
    SourceReference,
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
                        "grounded": True,
                        "sources": [
                            {
                                "chunk_id": 12,
                                "document_id": 3,
                                "evidence": "OAuth2 client flow setup: 40 hours.",
                            }
                        ],
                    },
                    {
                        "name": "Role Guards",
                        "estimated_hours": 80,
                        "grounded": True,
                        "sources": [
                            {
                                "chunk_id": 12,
                                "document_id": 3,
                                "evidence": "OAuth2 token verification: 20h.",
                            },
                            {
                                "chunk_id": 19,
                                "document_id": 5,
                                "evidence": "RBAC policy enforcement: 60h.",
                            },
                        ],
                    },
                    {
                        "name": "Loyalty Engine",
                        "estimated_hours": None,
                        "grounded": False,
                        "sources": [],
                    },
                ],
            }
        ],
        "sources": [
            {
                "chunk_id": 12,
                "relevance": "high",
                "used_for": "Baseline OAuth2 auth effort",
            },
            {
                "chunk_id": 19,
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
    assert estimate.modules[0].tasks[0].grounded is True
    assert estimate.modules[0].tasks[0].sources == [
        SourceReference(
            chunk_id=12,
            document_id=3,
            evidence="OAuth2 client flow setup: 40 hours.",
        )
    ]
    assert estimate.modules[0].tasks[2].grounded is False
    assert estimate.modules[0].tasks[2].estimated_hours is None
    assert estimate.modules[0].tasks[2].sources == []
    assert estimate.sources[0].chunk_id == 12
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
        (SourceCitation, {"chunk_id": 0, "relevance": "high", "used_for": "Auth"}, r"greater than or equal to 1"),
        (SourceCitation, {"chunk_id": 1, "relevance": "invalid", "used_for": "Auth"}, r"Input should be"),
        (SourceCitation, {"chunk_id": 1, "relevance": "high", "used_for": ""}, r"at least 1 character"),
        (SourceCitation, {"chunk_id": 1, "relevance": "high", "used_for": "Auth", "extra": 1}, r"Extra inputs"),
        (
            SourceReference,
            {"chunk_id": 0, "document_id": 1, "evidence": "OAuth2 40h"},
            r"greater than or equal to 1",
        ),
        (
            SourceReference,
            {"chunk_id": 1, "document_id": 0, "evidence": "OAuth2 40h"},
            r"greater than or equal to 1",
        ),
        (
            SourceReference,
            {"chunk_id": 1, "document_id": 1, "evidence": "   "},
            r"at least 1 character",
        ),
        (
            SourceReference,
            {"chunk_id": 1, "document_id": 1, "evidence": "OAuth2 40h", "extra": 1},
            r"Extra inputs",
        ),
        (Assumption, {"description": "", "impact": "low", "rationale": "Missing"}, r"at least 1 character"),
        (Assumption, {"description": "Scope", "impact": "critical", "rationale": "Missing"}, r"Input should be"),
        (TaskItem, {"name": "", "estimated_hours": None, "grounded": False}, r"at least 1 character"),
        (
            TaskItem,
            {
                "name": "API",
                "estimated_hours": -1,
                "grounded": True,
                "sources": [{"chunk_id": 1, "document_id": 1, "evidence": "API"}],
            },
            r"greater than or equal to 0",
        ),
        (
            TaskItem,
            {"name": "API", "estimated_hours": 10, "grounded": True, "sources": []},
            r"at least one SourceReference",
        ),
        (
            TaskItem,
            {
                "name": "API",
                "estimated_hours": None,
                "grounded": True,
                "sources": [{"chunk_id": 1, "document_id": 1, "evidence": "API"}],
            },
            r"non-null estimated_hours",
        ),
        (
            TaskItem,
            {"name": "Loyalty", "estimated_hours": 20, "grounded": False, "sources": []},
            r"null estimated_hours",
        ),
        (
            TaskItem,
            {
                "name": "Loyalty",
                "estimated_hours": None,
                "grounded": False,
                "sources": [{"chunk_id": 1, "document_id": 1, "evidence": "Loyalty"}],
            },
            r"empty sources",
        ),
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
        "citation_chunk_id_zero",
        "citation_invalid_relevance",
        "citation_empty_used_for",
        "citation_extra_field",
        "source_ref_chunk_id_zero",
        "source_ref_document_id_zero",
        "source_ref_blank_evidence",
        "source_ref_extra_field",
        "assumption_empty_description",
        "assumption_invalid_impact",
        "task_empty_name",
        "task_negative_hours",
        "task_grounded_empty_sources",
        "task_grounded_null_hours",
        "task_ungrounded_with_hours",
        "task_ungrounded_with_sources",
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
        context_block='<source chunk_id="7" document_id="2" chunk_type="budget_component">OAuth2 gateway</source>',
        kept_chunks=[chunk],
        dropped_count=1,
        token_count=24,
    )
    assert result.kept_chunks == [chunk]
    assert result.dropped_count == 1
    assert result.token_count == 24


def test_citation_report_and_line_citation_construction() -> None:
    """
    GIVEN valid grounded, dangling, and insufficient LineCitation records
    WHEN CitationReport validates the summary and line entries
    THEN counts, citation ID lists, and line statuses are preserved with strict extra rejection.
    """
    report = CitationReport(
        total_lines=3,
        grounded_lines=1,
        dangling_lines=1,
        insufficient_lines=1,
        verified_citations=[12],
        dangling_citations=[999],
        lines=[
            LineCitation(
                module_name="Auth",
                task_name="OAuth2 login",
                status="grounded",
                cited_chunk_ids=[12],
                missing_chunk_ids=[],
            ),
            LineCitation(
                module_name="Payments",
                task_name="Stripe webhook",
                status="dangling",
                cited_chunk_ids=[12, 999],
                missing_chunk_ids=[999],
            ),
            LineCitation(
                module_name="Loyalty",
                task_name="Points engine",
                status="insufficient",
                cited_chunk_ids=[],
                missing_chunk_ids=[],
            ),
        ],
    )
    assert report.total_lines == 3
    assert report.verified_citations == [12]
    assert report.dangling_citations == [999]
    assert report.lines[1].status == "dangling"

    with pytest.raises(ValidationError, match=r"Extra inputs"):
        CitationReport.model_validate({**report.model_dump(), "extra": 1})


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
