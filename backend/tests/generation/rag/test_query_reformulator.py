# tests/generation/rag/test_query_reformulator.py
"""Unit tests for ``QueryReformulator``, deterministic query helpers, and DI gating."""

# --- Python Standard Library ---
from typing import Any, Final
from unittest.mock import AsyncMock, patch

# --- Third Party Libraries ---
from pydantic import SecretStr
import pytest
import structlog.testing

# --- App modules ---
from aie_estimator.dependencies.rag_dependencies import get_query_reformulator
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.generation.rag.query_reformulator import (
    QueryReformulationError,
    QueryReformulator,
    _RewrittenQuery,
    build_search_filters,
    compose_search_queries,
    compose_search_text,
)
from aie_estimator.schemas.query_reformulation import EstimationQuery
from aie_estimator.schemas.search import SearchFilters
from aie_estimator.settings import Environment, Settings

_CALL_LLM_TARGET: Final[str] = "aie_estimator.generation.rag.query_reformulator.call_llm"


def _make_llm_response(
    result: Any,
    *,
    model: str = "gpt-5-mini",
    cost_usd: float | None = 0.0005,
) -> dict[str, Any]:
    """Build a standardized provider response dictionary matching ``call_llm`` output."""
    return {
        "result": result,
        "model": model,
        "provider": "litellm",
        "finish_reason": "stop",
        "usage": {"input_tokens": 120, "output_tokens": 60},
        "cost_usd": cost_usd,
    }


def test_compose_search_text_joins_grounded_fields_and_drops_empty() -> None:
    """
    GIVEN an EstimationQuery with populated, duplicate, whitespace-only, and null fields
    WHEN compose_search_text is invoked
    THEN grounded fields are joined cleanly without blank placeholders or duplicate entries.
    """
    query = EstimationQuery(
        function="B2B invoicing platform",
        technologies=["Python FastAPI", "PostgreSQL", "python fastapi", "   "],
        sector="finance",
        country="ES",
        regulations=["GDPR", "PSD2", "gdpr"],
        constraints=["12 week launch", ""],
    )
    assert (
        compose_search_text(query)
        == "B2B invoicing platform, Python FastAPI, PostgreSQL, finance, ES, GDPR, PSD2, 12 week launch"
    )

    minimal = EstimationQuery(function="Internal reporting portal")
    assert compose_search_text(minimal) == "Internal reporting portal"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            EstimationQuery(
                function="E-commerce checkout API",
                capabilities=["Stripe payment integration"],
                technologies=["Ruby on Rails"],
                sector="ecommerce",
            ),
            ["E-commerce checkout API, Ruby on Rails, ecommerce, Stripe payment integration"],
        ),
        (
            EstimationQuery(
                function="Patient telemedicine portal",
                capabilities=[
                    "video consultation",
                    "electronic prescriptions",
                    "VIDEO CONSULTATION",
                    "   ",
                    "FHIR patient records",
                ],
                sector="healthcare",
            ),
            ["video consultation", "electronic prescriptions", "FHIR patient records"],
        ),
        (
            EstimationQuery(
                function="Factory telemetry dashboard",
                capabilities=["SCADA ingestion", "  ", "scada ingestion"],
                sector="industrial",
            ),
            ["Factory telemetry dashboard, industrial, SCADA ingestion"],
        ),
        (
            EstimationQuery(
                function="E-commerce checkout API",
                capabilities=["e-commerce checkout api"],
                sector="ecommerce",
            ),
            ["E-commerce checkout API, ecommerce"],
        ),
        (
            EstimationQuery(function="Single fallback sentence"),
            ["Single fallback sentence"],
        ),
    ],
    ids=[
        "single_capability_appended_to_search_text",
        "multi_capability_deduped_preserving_order",
        "duplicate_and_blank_collapse_to_single_appended_query",
        "single_capability_already_in_search_text_not_duplicated",
        "zero_capabilities_uses_search_text",
    ],
)
def test_compose_search_queries_behavior(query: EstimationQuery, expected: list[str]) -> None:
    """
    GIVEN an EstimationQuery with 0, 1, or multiple capabilities (including blanks and case duplicates)
    WHEN compose_search_queries is invoked
    THEN >=2 distinct capabilities return per-capability queries, 1 capability appends to search_text unless already present, and 0 returns [compose_search_text(query)].

    :param query: Input EstimationQuery fixture.
    :param expected: Expected list of composed search queries.
    """
    assert compose_search_queries(query) == expected


@pytest.mark.parametrize(
    ("sector", "expected_filter"),
    [
        ("finance", SearchFilters(client_sectors=["finance"])),
        ("ecommerce", SearchFilters(client_sectors=["ecommerce"])),
        ("healthcare", SearchFilters(client_sectors=["healthcare"])),
        ("industrial", SearchFilters(client_sectors=["industrial"])),
        ("education", SearchFilters(client_sectors=["education"])),
        ("government", SearchFilters(client_sectors=["government"])),
        ("logistics", SearchFilters(client_sectors=["logistics"])),
        ("media", SearchFilters(client_sectors=["media"])),
        ("  Healthcare  ", SearchFilters(client_sectors=["healthcare"])),
        ("ECOMMERCE", SearchFilters(client_sectors=["ecommerce"])),
        ("aerospace", None),
        ("   ", None),
        (None, None),
    ],
    ids=[
        "finance",
        "ecommerce",
        "healthcare",
        "industrial",
        "education",
        "government",
        "logistics",
        "media",
        "mixed_case_with_spaces",
        "uppercase_ecommerce",
        "out_of_corpus_aerospace",
        "whitespace_sector",
        "none_sector",
    ],
)
def test_build_search_filters_conservative_sector_projection(
    sector: str | None,
    expected_filter: SearchFilters | None,
) -> None:
    """
    GIVEN an EstimationQuery with corpus-aligned, capitalized, out-of-corpus, or missing sector
    WHEN build_search_filters is invoked
    THEN only corpus-aligned sectors map to SearchFilters(client_sectors=[...]) and all others return None.

    :param sector: Raw sector value on EstimationQuery.
    :param expected_filter: Expected SearchFilters instance or None.
    """
    query = EstimationQuery(
        function="Core software platform",
        technologies=["Python FastAPI", "PostgreSQL"],
        sector=sector,
        country="ES",
        regulations=["GDPR"],
    )
    assert build_search_filters(query) == expected_filter


@pytest.mark.anyio
@pytest.mark.parametrize("blank_transcript", ["", "   ", "\n\t  "], ids=["empty", "spaces", "whitespace"])
async def test_reformulate_rejects_blank_transcript_without_calling_llm(blank_transcript: str) -> None:
    """
    GIVEN an empty or whitespace-only transcript
    WHEN QueryReformulator.reformulate is awaited
    THEN ValueError is raised immediately without invoking call_llm.

    :param blank_transcript: Blank transcript string.
    """
    reformulator = QueryReformulator(model="reasoner-fast", max_tokens=2048)
    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock) as mock_call_llm:
        with pytest.raises(ValueError, match=r"cannot be blank"):
            await reformulator.reformulate(blank_transcript)
        mock_call_llm.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("transcript", "extracted", "expected_sub_queries", "expected_filters"),
    [
        (
            "01_clear: We want an ecommerce checkout API in Ruby on Rails for Spain with GDPR.",
            EstimationQuery(
                function="E-commerce checkout API",
                capabilities=["Stripe checkout flow"],
                technologies=["Ruby on Rails"],
                sector="ecommerce",
                scale="small",
                country="ES",
                regulations=["GDPR"],
            ),
            ["E-commerce checkout API, Ruby on Rails, ecommerce, ES, GDPR, Stripe checkout flow"],
            SearchFilters(client_sectors=["ecommerce"]),
        ),
        (
            "02_ambiguous: We are debating between an invoicing portal, customer CRM, or analytics dashboard.",
            EstimationQuery(
                function="B2B operations web platform",
                capabilities=["automated invoicing portal", "customer CRM module", "analytics reporting dashboard"],
                scale="unknown",
            ),
            ["automated invoicing portal", "customer CRM module", "analytics reporting dashboard"],
            None,
        ),
        (
            "03_hard: Multi-region aerospace telemetry ingestion, anomaly detection, and compliance audit trail.",
            EstimationQuery(
                function="Aerospace telemetry and compliance platform",
                capabilities=["telemetry data ingestion", "real-time anomaly detection", "compliance audit trail"],
                technologies=["Python FastAPI", "PostgreSQL"],
                sector="aerospace",
                scale="large",
                regulations=["ISO 27001"],
                constraints=["6 months delivery"],
            ),
            ["telemetry data ingestion", "real-time anomaly detection", "compliance audit trail"],
            None,
        ),
    ],
    ids=["01_clear", "02_ambiguous", "03_hard"],
)
async def test_reformulate_primary_extraction_scenarios(
    transcript: str,
    extracted: EstimationQuery,
    expected_sub_queries: list[str],
    expected_filters: SearchFilters | None,
) -> None:
    """
    GIVEN clear, ambiguous, or complex multi-capability client transcripts
    WHEN primary structured extraction succeeds via call_llm
    THEN ReformulationResult contains structured query, composed queries, conservative filters, and non-PII completion logs.

    :param transcript: Raw client transcript scenario.
    :param extracted: Mocked EstimationQuery returned by call_llm.
    :param expected_sub_queries: Expected sub_queries list.
    :param expected_filters: Expected SearchFilters or None.
    """
    reformulator = QueryReformulator(model="reasoner-fast", max_tokens=4096)
    with (
        patch(
            _CALL_LLM_TARGET,
            new_callable=AsyncMock,
            return_value=_make_llm_response(extracted, model="gpt-5-mini", cost_usd=0.0007),
        ) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await reformulator.reformulate(transcript)

    mock_call_llm.assert_awaited_once()
    call_kwargs = mock_call_llm.call_args.kwargs
    assert call_kwargs["response_model"] is EstimationQuery
    assert call_kwargs["opts"] == GenerationOptions(model="reasoner-fast", max_tokens=4096)

    assert result.used_fallback is False
    assert result.query == extracted
    assert result.sub_queries == expected_sub_queries
    assert result.filters == expected_filters
    assert result.model == "gpt-5-mini"
    assert result.cost_usd == pytest.approx(0.0007)
    if extracted.sector == "aerospace":
        assert "aerospace" in result.search_text

    completed_events = [entry for entry in captured_logs if entry.get("event") == "query_reformulation_completed"]
    assert len(completed_events) == 1
    assert completed_events[0]["used_fallback"] is False
    assert completed_events[0]["sub_query_count"] == len(expected_sub_queries)
    assert transcript not in str(captured_logs)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("primary_side_effect", "expected_error_type"),
    [
        (LLMProviderError("Router timeout"), "LLMProviderError"),
        (_make_llm_response({"function": ""}), "ValidationError"),
    ],
    ids=["llm_provider_error", "validation_error"],
)
async def test_reformulate_falls_back_on_primary_failure_with_non_pii_log(
    primary_side_effect: Any,
    expected_error_type: str,
) -> None:
    """
    GIVEN a primary extraction failure (LLMProviderError or ValidationError) and a valid fallback rewrite
    WHEN QueryReformulator.reformulate is awaited
    THEN a non-PII query_reformulation_fallback warning is logged and degraded ReformulationResult is returned.

    :param primary_side_effect: Exception or invalid response returned on first call_llm invocation.
    :param expected_error_type: Expected error_type logged in the fallback warning.
    """
    sensitive_transcript = "Client ACME Corp (alice@acme.test) needs a healthcare billing portal."
    fallback_response = _make_llm_response(
        _RewrittenQuery(query="Healthcare billing portal with patient invoicing"),
        model="gpt-5-mini",
        cost_usd=0.0003,
    )
    reformulator = QueryReformulator(model="reasoner-fast", max_tokens=3000)

    with (
        patch(
            _CALL_LLM_TARGET,
            new_callable=AsyncMock,
            side_effect=[primary_side_effect, fallback_response],
        ) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await reformulator.reformulate(sensitive_transcript)

    assert mock_call_llm.await_count == 2
    assert mock_call_llm.call_args_list[0].kwargs["response_model"] is EstimationQuery
    assert mock_call_llm.call_args_list[1].kwargs["response_model"] is _RewrittenQuery

    assert result.used_fallback is True
    assert result.query == EstimationQuery(function="Healthcare billing portal with patient invoicing")
    assert result.search_text == "Healthcare billing portal with patient invoicing"
    assert result.sub_queries == ["Healthcare billing portal with patient invoicing"]
    assert result.filters is None
    assert result.model == "gpt-5-mini"
    assert result.cost_usd == pytest.approx(0.0003)

    fallback_events = [entry for entry in captured_logs if entry.get("event") == "query_reformulation_fallback"]
    assert len(fallback_events) == 1
    assert fallback_events[0]["reason"] == "structured_extraction_failed"
    assert fallback_events[0]["error_type"] == expected_error_type
    assert fallback_events[0]["transcript_chars"] == len(sensitive_transcript)
    assert "alice@acme.test" not in str(captured_logs)
    assert "ACME Corp" not in str(captured_logs)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fallback_side_effect", "expected_error_type"),
    [
        (LLMProviderError("Fallback exhausted"), "LLMProviderError"),
        (_make_llm_response({"query": "   "}), "ValidationError"),
    ],
    ids=["fallback_provider_error", "fallback_blank_output"],
)
async def test_reformulate_raises_error_when_primary_and_fallback_both_fail(
    fallback_side_effect: Any,
    expected_error_type: str,
) -> None:
    """
    GIVEN both primary structured extraction and degraded fallback rewrite failing
    WHEN QueryReformulator.reformulate is awaited
    THEN a non-PII query_reformulation_failed error is logged and QueryReformulationError is raised.

    :param fallback_side_effect: Exception or invalid blank payload on the fallback call_llm invocation.
    :param expected_error_type: Expected error_type recorded in the failure log.
    """
    sensitive_transcript = "Confidential transcript from bob@secret.test about industrial ERP."
    reformulator = QueryReformulator(model="reasoner-fast", max_tokens=2048)

    with (
        patch(
            _CALL_LLM_TARGET,
            new_callable=AsyncMock,
            side_effect=[LLMProviderError("Primary failed"), fallback_side_effect],
        ),
        structlog.testing.capture_logs() as captured_logs,
    ):
        with pytest.raises(QueryReformulationError, match=r"primary and fallback"):
            await reformulator.reformulate(sensitive_transcript)

    failed_events = [entry for entry in captured_logs if entry.get("event") == "query_reformulation_failed"]
    assert len(failed_events) == 1
    assert failed_events[0]["error_type"] == expected_error_type
    assert failed_events[0]["transcript_chars"] == len(sensitive_transcript)
    assert "bob@secret.test" not in str(captured_logs)
    assert "Confidential transcript" not in str(captured_logs)


def test_get_query_reformulator_di_gating() -> None:
    """
    GIVEN Settings with no chat LLM keys, whitespace-only key, or a valid provider key
    WHEN get_query_reformulator is called
    THEN it returns None when credentials are unset/blank and a configured QueryReformulator when a key is present.
    """
    no_keys_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )
    assert get_query_reformulator(settings=no_keys_settings) is None

    blank_key_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=SecretStr("   "),
        anthropic_api_key=None,
        gemini_api_key=None,
        mistral_api_key=None,
        scaleway_api_key=None,
        nebius_api_key=None,
    )
    assert get_query_reformulator(settings=blank_key_settings) is None

    configured_settings = Settings(
        app_env=Environment.TEST,
        openai_api_key=SecretStr("sk-test-key"),
        query_reformulator_model="reasoner-deep",
        query_reformulator_max_tokens=2048,
    )
    reformulator = get_query_reformulator(settings=configured_settings)
    assert isinstance(reformulator, QueryReformulator)
    assert reformulator.model == "reasoner-deep"
    assert reformulator.max_tokens == 2048
