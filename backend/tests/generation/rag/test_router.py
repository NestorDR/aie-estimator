# tests/generation/rag/test_router.py
"""Unit tests for the cascading ``QueryRouter`` and explicit/rule document-type helpers."""

# --- Python Standard Library ---
from unittest.mock import AsyncMock, patch

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest
from structlog.testing import capture_logs

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.generation.rag.router import (
    QueryRouter,
    RouteClassification,
    RoutingDecision,
    match_document_type_rules,
    resolve_explicit_route,
)
from aie_estimator.schemas.embeddings import DOCUMENT_TYPES, DocumentType


@pytest.mark.parametrize(
    ("document_types", "expected"),
    [
        (
            ["meeting_transcript", "historical_budget", "meeting_transcript"],
            RoutingDecision(
                targets=["meeting_transcript", "historical_budget"],
                level="explicit",
                reason="Caller specified document_types.",
                routing_time_ms=0,
            ),
        ),
        (
            ["technical_doc"],
            RoutingDecision(
                targets=["technical_doc"],
                level="explicit",
                reason="Caller specified document_types.",
                routing_time_ms=0,
            ),
        ),
        (None, None),
    ],
    ids=["explicit-document-types-deduped", "single-document-type", "no-explicit-pin"],
)
def test_resolve_explicit_route_handles_document_types(
    document_types: list[DocumentType] | None,
    expected: RoutingDecision | None,
) -> None:
    """
    GIVEN optional filters.document_types
    WHEN resolve_explicit_route is called
    THEN non-empty lists deduplicate while preserving caller strings and order, and None returns None.

    :param document_types: Explicit document_types filter list, or None.
    :param expected: Expected RoutingDecision, or None when unpinned.
    """
    assert resolve_explicit_route(document_types) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How much did SAP cost in hours?", ["historical_budget"]),
        ("What did the client say in the kickoff meeting?", ["meeting_transcript"]),
        ("Check the API reference and runbook for version 2", ["technical_doc"]),
        (
            "What budget estimate was discussed during the client meeting for API reference specs?",
            ["historical_budget", "meeting_transcript", "technical_doc"],
        ),
        ("RBAC tenant isolation patterns", []),
    ],
    ids=["budgets-rule", "transcripts-rule", "technical-docs-case-insensitive-api", "multi-rule", "no-rule-match"],
)
def test_match_document_type_rules_matches_case_insensitive_english_patterns(
    query: str,
    expected: list[str],
) -> None:
    """
    GIVEN an English search query
    WHEN match_document_type_rules evaluates compiled re.IGNORECASE patterns
    THEN matching document types are returned in canonical order without calling an LLM.

    :param query: Search query to classify with regex rules.
    :param expected: Expected list of matched document types.
    """
    assert match_document_type_rules(query) == expected


@pytest.mark.anyio
async def test_query_router_resolves_level_1_rules_without_llm() -> None:
    """
    GIVEN a query matching Level 1 budget vocabulary rules
    WHEN QueryRouter.route is awaited
    THEN level='rules' resolves without invoking call_llm and emits PII-safe query_routing_completed.
    """
    router = QueryRouter(model="reasoner-fast", max_tokens=512)
    query = "How much did SAP cost in total hours?"

    with (
        patch("aie_estimator.generation.rag.router.call_llm", new_callable=AsyncMock) as mock_call_llm,
        capture_logs() as logs,
    ):
        decision = await router.route(query)

    mock_call_llm.assert_not_called()
    assert decision.level == "rules"
    assert decision.targets == ["historical_budget"]
    assert decision.routing_time_ms >= 0

    events = [entry for entry in logs if entry["event"] == "query_routing_completed"]
    assert len(events) == 1
    assert events[0]["level"] == "rules"
    assert events[0]["document_types"] == ["historical_budget"]
    assert events[0]["model"] is None
    assert "SAP" not in str(logs)


@pytest.mark.anyio
async def test_query_router_delegates_unmatched_query_to_llm_classifier_and_deduplicates() -> None:
    """
    GIVEN a query that misses Level 1 rules
    WHEN QueryRouter.route receives a structured RouteClassification with duplicate targets
    THEN it deduplicates targets, returns level='classifier' with reason, and omits query/reason from logs.
    """
    router = QueryRouter(model="reasoner-fast", max_tokens=1024)
    query = "RBAC tenant isolation patterns across enterprise apps"
    classification = RouteClassification(
        targets=["technical_doc", "historical_budget", "technical_doc"],
        reason="Architecture patterns and implementation sizing span technical docs and budgets.",
    )

    with (
        patch(
            "aie_estimator.generation.rag.router.call_llm",
            new_callable=AsyncMock,
            return_value={
                "result": classification.model_dump(),
                "model": "gpt-4o-mini",
                "cost_usd": 0.00012,
            },
        ) as mock_call_llm,
        capture_logs() as logs,
    ):
        decision = await router.route(query)

    mock_call_llm.assert_awaited_once()
    assert decision.level == "classifier"
    assert decision.targets == ["technical_doc", "historical_budget"]
    assert "Architecture patterns" in decision.reason

    events = [entry for entry in logs if entry["event"] == "query_routing_completed"]
    assert len(events) == 1
    assert events[0]["level"] == "classifier"
    assert events[0]["document_types"] == ["technical_doc", "historical_budget"]
    assert events[0]["model"] == "gpt-4o-mini"
    assert events[0]["cost_usd"] == pytest.approx(0.00012)
    serialized = str(logs)
    assert "RBAC tenant isolation" not in serialized
    assert "Architecture patterns" not in serialized


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("side_effect", "expected_error_type"),
    [
        (LLMProviderError("Provider timeout"), "LLMProviderError"),
        (
            {"result": {"targets": [], "reason": "bad"}, "model": "reasoner-fast"},
            "ValidationError",
        ),
    ],
    ids=["provider-error", "invalid-classification-schema"],
)
async def test_query_router_falls_back_to_all_document_types_on_classifier_failure(
    side_effect: object,
    expected_error_type: str,
) -> None:
    """
    GIVEN a query that reaches Level 2 and a classifier raising LLMProviderError or returning invalid output
    WHEN QueryRouter.route is awaited
    THEN it emits query_routing_fallback without PII and returns all document types at level='fallback'.

    :param side_effect: Exception or malformed LLM result returned by call_llm.
    :param expected_error_type: Expected error class name recorded in fallback logs.
    """
    router = QueryRouter(model="reasoner-fast", max_tokens=512)
    query = "Tenant isolation strategy for regulated healthcare data"

    patch_kwargs = {"side_effect": side_effect} if isinstance(side_effect, Exception) else {"return_value": side_effect}
    with (
        patch("aie_estimator.generation.rag.router.call_llm", new_callable=AsyncMock, **patch_kwargs),
        capture_logs() as logs,
    ):
        decision = await router.route(query)

    assert decision.level == "fallback"
    assert decision.targets == list(DOCUMENT_TYPES)
    fallback_logs = [entry for entry in logs if entry["event"] == "query_routing_fallback"]
    assert len(fallback_logs) == 1
    assert fallback_logs[0]["reason"] == "classification_failed"
    assert fallback_logs[0]["error_type"] == expected_error_type
    assert fallback_logs[0]["model"] == "reasoner-fast"
    assert "Tenant isolation" not in str(logs)


@pytest.mark.anyio
async def test_query_router_rejects_blank_query() -> None:
    """
    GIVEN an empty or whitespace-only query
    WHEN QueryRouter.route is awaited
    THEN ValueError is raised before calling rules or call_llm.
    """
    router = QueryRouter()
    with pytest.raises(ValueError, match=r"cannot be blank"):
        await router.route("   ")

    with pytest.raises(ValidationError, match=r"at least 1 character"):
        RouteClassification(targets=["historical_budget"], reason="   ")
