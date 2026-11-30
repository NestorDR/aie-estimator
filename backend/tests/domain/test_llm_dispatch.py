# tests/domain/test_llm_dispatch.py
"""Unit tests for the shared domain LLM dispatch and normalization helper."""

# --- Python Standard Library ---
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.domain.llm_dispatch import dispatch_and_normalize
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.schemas.estimations import (
    ComponentEstimation,
    DeveloperEstimation,
    HoursRange,
)
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE


@pytest.mark.anyio
async def test_dispatch_and_normalize_applies_scope_filter_and_metadata() -> None:
    """
    GIVEN call_llm returning a DeveloperEstimation dictionary
    WHEN dispatch_and_normalize is awaited
    THEN it validates the schema, enforces scope filtering, and normalizes tier/cache metadata.
    """
    estimate_payload = DeveloperEstimation(
        summary="Backend API and PostgreSQL schema implementation.",
        confidence_pct=80,
        components=[ComponentEstimation(name="API", estimated_hours=40)],
        total_hours_range=HoursRange(min_hours=35, max_hours=50),
    ).model_dump()
    mock_call = AsyncMock(
        return_value={
            "result": estimate_payload,
            "model": DEFAULT_FAST_PROFILE,
            "provider": "litellm",
            "cost_usd": 0.001,
            "usage": {"input_tokens": 50, "output_tokens": 25, "total_tokens": 75},
        }
    )

    with patch("aie_estimator.domain.llm_dispatch.call_llm", new=mock_call):
        result: dict[str, Any] = await dispatch_and_normalize(
            system_prompt="System prompt",
            user_prompt="User prompt",
            opts=GenerationOptions(model=DEFAULT_FAST_PROFILE),
            version="v3",
            tier=Tier.DEVELOPER,
            tier_rule="caller_header",
            response_model=DeveloperEstimation,
        )

    assert isinstance(result["result"], DeveloperEstimation)
    assert result["tier"] is Tier.DEVELOPER
    assert result["tier_rule"] == "caller_header"
    assert result["prompt_version"] == "v3"
    assert result["cached"] is False
    assert isinstance(result["latency_ms"], int)


@pytest.mark.anyio
async def test_dispatch_and_normalize_raises_llm_provider_error_on_invalid_result() -> None:
    """
    GIVEN call_llm returning a payload that fails Pydantic schema validation
    WHEN dispatch_and_normalize is awaited
    THEN it raises LLMProviderError mentioning unexpected result type.
    """
    mock_call = AsyncMock(return_value={"result": {"invalid": True}})

    with (
        patch("aie_estimator.domain.llm_dispatch.call_llm", new=mock_call),
        pytest.raises(LLMProviderError, match=r"Unexpected result type"),
    ):
        await dispatch_and_normalize(
            system_prompt="System prompt",
            user_prompt="User prompt",
            opts=GenerationOptions(model=DEFAULT_FAST_PROFILE),
            version="v3",
            tier=Tier.DEVELOPER,
            tier_rule="default",
            response_model=DeveloperEstimation,
        )


@pytest.mark.anyio
async def test_dispatch_and_normalize_wraps_unexpected_exception_and_logs_failure() -> None:
    """
    GIVEN call_llm raising a RuntimeError
    WHEN dispatch_and_normalize is awaited
    THEN it logs estimation_generation_failed and raises LLMProviderError.
    """
    mock_log = MagicMock()
    with (
        patch("aie_estimator.domain.llm_dispatch.call_llm", new=AsyncMock(side_effect=RuntimeError("boom"))),
        patch("aie_estimator.domain.llm_dispatch.log", new=mock_log),
        pytest.raises(LLMProviderError, match=r"LLM call failed"),
    ):
        await dispatch_and_normalize(
            system_prompt="System prompt",
            user_prompt="User prompt",
            opts=GenerationOptions(model=DEFAULT_FAST_PROFILE),
            version="v3",
            tier=Tier.DEVELOPER,
            tier_rule="default",
            response_model=DeveloperEstimation,
        )

    mock_log.exception.assert_called_once()
    assert mock_log.exception.call_args.args == ("estimation_generation_failed",)
