# tests/generation/rag/test_query_transform.py
"""Unit tests for ``choose_technique`` and ``QueryTransformer`` offline behavior."""

# --- Python Standard Library ---
from typing import Any, Final
from unittest.mock import AsyncMock, patch

# --- Third Party Libraries ---
import pytest
import structlog.testing

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.generation.rag.query_transform import (
    QueryTransformer,
    _QueryTransformation,
    choose_technique,
)
from aie_estimator.schemas.search import TransformStrategy

_CALL_LLM_TARGET: Final[str] = "aie_estimator.generation.rag.query_transform.call_llm"


def _make_llm_response(
    result: Any,
    *,
    model: str = "gpt-5-mini",
    cost_usd: float | None = 0.0002,
) -> dict[str, Any]:
    """Build a standardized provider response dictionary matching ``call_llm`` output."""
    return {
        "result": result,
        "model": model,
        "provider": "litellm",
        "finish_reason": "stop",
        "usage": {"input_tokens": 90, "output_tokens": 45},
        "cost_usd": cost_usd,
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("OAuth 2.0 authentication", "passthrough"),
        ("HIPAA compliant healthcare integration", "passthrough"),
        ("  one two three four five  ", "passthrough"),
        ("How much does OAuth 2.0 authentication cost for an enterprise portal", "expansion"),
        ("How much does OAuth 2.0 with Node.js cost for enterprise apps", "expansion"),
        ("How to estimate single sign on with Active Directory.", "expansion"),
        (
            "Build OAuth2 login, Stripe billing, and real-time analytics dashboard for B2B",
            "decomposition",
        ),
        (
            "Estimate SSO login and role permissions and billing webhooks for a SaaS app",
            "decomposition",
        ),
        (
            "Build an authentication module. Also add Stripe recurring billing.",
            "decomposition",
        ),
        (
            "We need a multi-tenant portal with audit logs plus custom reporting; also mobile sync",
            "decomposition",
        ),
        (
            " ".join(["module"] * 25),
            "decomposition",
        ),
    ],
    ids=[
        "short_3_words_passthrough",
        "short_4_words_passthrough",
        "short_5_words_passthrough",
        "mid_length_single_intent_expansion",
        "mid_length_version_dots_stay_expansion",
        "mid_length_single_trailing_period_expansion",
        "comma_and_connectors_decomposition",
        "repeated_and_connectors_decomposition",
        "two_sentences_decomposition",
        "plus_and_semicolon_decomposition",
        "long_25_words_decomposition",
    ],
)
def test_choose_technique_deterministic_gating(query: str, expected: TransformStrategy) -> None:
    """
    GIVEN queries spanning word count, connector count, and sentence boundaries
    WHEN choose_technique classifies each query
    THEN short (< 6 words) routes to passthrough, long/multi-topic to decomposition, and remaining to expansion.

    :param query: Input natural-language search query.
    :param expected: Expected transformation strategy.
    """
    assert choose_technique(query) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("blank_query", ["", "   ", "\n\t  "], ids=["empty", "spaces", "whitespace"])
async def test_transform_rejects_blank_query_without_calling_llm(blank_query: str) -> None:
    """
    GIVEN an empty or whitespace-only search query
    WHEN QueryTransformer.transform is awaited
    THEN ValueError is raised immediately without invoking call_llm.

    :param blank_query: Blank search query string.
    """
    transformer = QueryTransformer()
    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock) as mock_call_llm:
        with pytest.raises(ValueError, match=r"cannot be blank"):
            await transformer.transform(blank_query)
        mock_call_llm.assert_not_called()


@pytest.mark.anyio
async def test_transform_passthrough_skips_llm_and_logs_non_pii() -> None:
    """
    GIVEN a crisp query shorter than 6 words
    WHEN QueryTransformer.transform is awaited
    THEN call_llm is never invoked and passthrough QueryTransformResult and non-PII log are returned.
    """
    transformer = QueryTransformer()
    query = "OAuth 2.0 authentication"

    with (
        patch(_CALL_LLM_TARGET, new_callable=AsyncMock) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await transformer.transform(query)

    mock_call_llm.assert_not_called()
    assert result.technique == "passthrough"
    assert result.sub_queries == [query]
    assert result.transform_time_ms >= 0

    completed = [entry for entry in captured_logs if entry.get("event") == "query_transform_completed"]
    assert len(completed) == 1
    assert completed[0]["technique"] == "passthrough"
    assert completed[0]["sub_query_count"] == 1
    assert query not in str(captured_logs)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("query", "expected_technique", "llm_sub_queries", "expected_sub_queries"),
    [
        (
            "How much does single sign on integration cost for an enterprise SaaS",
            "expansion",
            [
                "enterprise SSO authentication integration",
                "SAML OAuth2 single sign-on effort",
                "ENTERPRISE SSO AUTHENTICATION INTEGRATION",
            ],
            [
                "enterprise SSO authentication integration",
                "SAML OAuth2 single sign-on effort",
            ],
        ),
        (
            "Build OAuth2 login, Stripe subscription billing, and HIPAA patient dashboard",
            "decomposition",
            [
                "OAuth2 authentication login module",
                "Stripe recurring subscription billing",
                "HIPAA compliant patient dashboard",
            ],
            [
                "OAuth2 authentication login module",
                "Stripe recurring subscription billing",
                "HIPAA compliant patient dashboard",
            ],
        ),
    ],
    ids=["expansion_deduped", "decomposition_multi_topic"],
)
async def test_transform_expansion_and_decomposition_bounded_without_pii_logs(
    query: str,
    expected_technique: TransformStrategy,
    llm_sub_queries: list[str],
    expected_sub_queries: list[str],
) -> None:
    """
    GIVEN a mid-length expansion query or multi-topic decomposition query
    WHEN QueryTransformer.transform calls call_llm
    THEN bounded deduplicated sub-queries are returned and telemetry excludes raw queries and sub-queries.

    :param query: Input natural-language search query.
    :param expected_technique: Expected classification and returned technique.
    :param llm_sub_queries: Mocked LLM sub-query strings.
    :param expected_sub_queries: Expected deduplicated sub-queries capped to max_subqueries.
    """
    transformer = QueryTransformer(model="reasoner-fast", max_tokens=2048, max_subqueries=2 if expected_technique == "expansion" else 4)
    with (
        patch(
            _CALL_LLM_TARGET,
            new_callable=AsyncMock,
            return_value=_make_llm_response(
                _QueryTransformation(sub_queries=llm_sub_queries),
                model="gpt-5-mini",
                cost_usd=0.0004,
            ),
        ) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await transformer.transform(query)

    mock_call_llm.assert_awaited_once()
    call_kwargs = mock_call_llm.call_args.kwargs
    assert call_kwargs["response_model"] is _QueryTransformation
    assert call_kwargs["opts"] == GenerationOptions(model="reasoner-fast", max_tokens=2048)

    assert result.technique == expected_technique
    assert result.sub_queries == expected_sub_queries

    completed = [entry for entry in captured_logs if entry.get("event") == "query_transform_completed"]
    assert len(completed) == 1
    assert completed[0]["technique"] == expected_technique
    assert completed[0]["sub_query_count"] == len(expected_sub_queries)
    assert completed[0]["model"] == "gpt-5-mini"
    assert completed[0]["cost_usd"] == pytest.approx(0.0004)
    serialized = str(captured_logs)
    assert query not in serialized
    for sub_query in llm_sub_queries:
        assert sub_query not in serialized


@pytest.mark.anyio
async def test_transform_caps_subqueries_to_configured_max() -> None:
    """
    GIVEN max_subqueries=2 and an LLM response returning 4 valid sub-queries
    WHEN QueryTransformer.transform executes
    THEN sub_queries is defensively sliced to 2 entries.
    """
    transformer = QueryTransformer(max_subqueries=2)
    payload = _QueryTransformation(
        sub_queries=["subquery one", "subquery two", "subquery three", "subquery four"]
    )
    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock, return_value=_make_llm_response(payload)):
        result = await transformer.transform("Build auth, billing, reporting, and notifications")

    assert result.sub_queries == ["subquery one", "subquery two"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("llm_side_effect", "expected_reason"),
    [
        (LLMProviderError("Provider timeout"), "transformation_failed"),
        (_make_llm_response({"sub_queries": []}), "transformation_failed"),
        (_make_llm_response({"sub_queries": ["   "]}), "transformation_failed"),
    ],
    ids=["provider_error", "empty_list_validation_error", "blank_query_validation_error"],
)
async def test_transform_fails_open_to_passthrough_with_non_pii_warning(
    llm_side_effect: Any,
    expected_reason: str,
) -> None:
    """
    GIVEN a provider error or schema validation failure from call_llm
    WHEN QueryTransformer.transform is awaited
    THEN a non-PII query_transform_fallback warning is emitted and passthrough [query] is returned.

    :param llm_side_effect: Exception or invalid payload returned by patched call_llm.
    :param expected_reason: Expected fallback reason code in warning telemetry.
    """
    sensitive_query = "Estimate portal for alice@acme.test with billing and user management"
    transformer = QueryTransformer(model="reasoner-fast")

    with (
        patch(_CALL_LLM_TARGET, new_callable=AsyncMock, side_effect=[llm_side_effect]),
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await transformer.transform(sensitive_query)

    assert result.technique == "passthrough"
    assert result.sub_queries == [sensitive_query]

    fallback_events = [entry for entry in captured_logs if entry.get("event") == "query_transform_fallback"]
    assert len(fallback_events) == 1
    assert fallback_events[0]["reason"] == expected_reason
    assert "alice@acme.test" not in str(captured_logs)
    assert sensitive_query not in str(captured_logs)
