# tests/generation/agentic/test_critic.py
"""Unit tests for the Actor-Critic-Boss Critic auditing service."""

# --- Python Standard Library ---
from unittest.mock import AsyncMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.agentic.critic import Critic
from aie_estimator.generation.conversation.models import ProjectMetadata
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.schemas.acb import CriticFeedback, CriticIssue
from aie_estimator.schemas.estimations import (
    ComponentEstimation,
    DeveloperEstimation,
    HoursRange,
)
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE


def _sample_developer_estimate() -> DeveloperEstimation:
    """
    Build a minimal valid DeveloperEstimation for Critic tests.

    :return: Validated ``DeveloperEstimation`` instance.
    """
    return DeveloperEstimation(
        summary="Initial developer estimate covering API and database.",
        confidence_pct=80,
        components=[ComponentEstimation(name="Backend API", estimated_hours=60)],
        total_hours_range=HoursRange(min_hours=50, max_hours=75),
    )


@pytest.mark.anyio
async def test_critic_review_returns_structured_feedback_and_telemetry() -> None:
    """
    GIVEN call_llm returning a valid CriticFeedback and usage metadata
    WHEN Critic.review is awaited
    THEN it returns CriticOutcome with parsed feedback, tokens, and cost_usd.
    """
    expected = CriticFeedback(
        verdict="needs_iteration",
        issues=[
            CriticIssue(
                category="missing_component",
                severity="major",
                field_path="components",
                description="Authentication module is missing from components.",
                suggested_fix="Add an Auth component with estimated hours.",
            )
        ],
        confidence_in_review=85,
    )
    mock_call = AsyncMock(
        return_value={
            "result": expected,
            "model": DEFAULT_FAST_PROFILE,
            "provider": "litellm",
            "cost_usd": 0.0012,
            "usage": {"input_tokens": 120, "output_tokens": 60, "total_tokens": 180},
        }
    )

    with patch("aie_estimator.generation.agentic.critic.call_llm", new=mock_call):
        critic = Critic(model=DEFAULT_FAST_PROFILE)
        outcome = await critic.review(
            transcript="Build a secure SaaS API with OAuth2.",
            metadata=ProjectMetadata(project_name="SaaS API"),
            tier=Tier.DEVELOPER,
            result=_sample_developer_estimate(),
        )

    assert outcome.feedback.verdict == "needs_iteration"
    assert outcome.input_tokens == 120
    assert outcome.output_tokens == 60
    assert outcome.cost_usd == pytest.approx(0.0012)


@pytest.mark.anyio
async def test_critic_review_degrades_gracefully_on_provider_error() -> None:
    """
    GIVEN call_llm raising a RuntimeError
    WHEN Critic.review is awaited
    THEN it degrades gracefully to accept with confidence_in_review=0.
    """
    with patch(
        "aie_estimator.generation.agentic.critic.call_llm",
        new=AsyncMock(side_effect=RuntimeError("Upstream timeout")),
    ):
        critic = Critic(model=DEFAULT_FAST_PROFILE)
        outcome = await critic.review(
            transcript="Build a secure SaaS API with OAuth2.",
            metadata=ProjectMetadata(),
            tier=Tier.DEVELOPER,
            result=_sample_developer_estimate(),
        )

    assert outcome.feedback.verdict == "accept"
    assert outcome.feedback.issues == []
    assert outcome.feedback.confidence_in_review == 0
