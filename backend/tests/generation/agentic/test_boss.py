# tests/generation/agentic/test_boss.py
"""Unit tests for the deterministic Actor-Critic-Boss Boss orchestrator."""

# --- Python Standard Library ---
from unittest.mock import AsyncMock

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.agentic.boss import Boss
from aie_estimator.schemas.acb import CriticFeedback, CriticIssue
from aie_estimator.schemas.estimations import (
    LOW_CONFIDENCE_THRESHOLD,
    ComponentEstimation,
    DeveloperEstimation,
    HoursRange,
)


def _sample_developer_estimate(confidence_pct: int = 80) -> DeveloperEstimation:
    """
    Build a minimal valid DeveloperEstimation for Boss tests.

    :param confidence_pct: Confidence percentage assigned to the sample estimate.

    :return: Validated ``DeveloperEstimation`` instance.
    """
    return DeveloperEstimation(
        summary="Initial developer estimate covering API and database.",
        confidence_pct=confidence_pct,
        components=[ComponentEstimation(name="Backend API", estimated_hours=60)],
        total_hours_range=HoursRange(min_hours=50, max_hours=75),
    )


def _blocking_feedback(verdict: str = "needs_iteration") -> CriticFeedback:
    """
    Build a CriticFeedback with one major defect.

    :param verdict: Critic verdict string (e.g., ``"needs_iteration"`` or ``"reject"``).

    :return: Validated ``CriticFeedback`` instance.
    """
    return CriticFeedback(
        verdict=verdict,  # type: ignore[arg-type]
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


@pytest.mark.anyio
async def test_boss_accept_on_first_pass() -> None:
    """
    GIVEN Critic accepting on iteration 0
    WHEN Boss.run executes
    THEN it returns the Actor draft unmodified with final_decision='accept' and iterations_run=1.
    """
    draft = _sample_developer_estimate()
    actor = AsyncMock(return_value=draft)
    critic = AsyncMock(return_value=CriticFeedback(verdict="accept", issues=[], confidence_in_review=92))

    result, trace = await Boss(max_iterations=2).run(actor=actor, critic=critic)

    assert result == draft
    assert trace.final_decision == "accept"
    assert trace.iterations_run == 1
    assert trace.iterations[0].decision_after == "accept"
    assert actor.await_count == 1
    assert critic.await_count == 1


@pytest.mark.anyio
async def test_boss_iterates_with_feedback_then_accepts() -> None:
    """
    GIVEN Critic returning needs_iteration on round 0 and accept on round 1
    WHEN Boss.run executes with max_iterations=2
    THEN Boss passes round 0 feedback to Actor on round 1 and accepts with iterations_run=2.
    """
    draft_v1 = _sample_developer_estimate(confidence_pct=70)
    draft_v2 = _sample_developer_estimate(confidence_pct=88)
    feedback_v1 = _blocking_feedback("needs_iteration")

    actor = AsyncMock(side_effect=[draft_v1, draft_v2])
    critic = AsyncMock(
        side_effect=[
            feedback_v1,
            CriticFeedback(verdict="accept", issues=[], confidence_in_review=90),
        ]
    )

    result, trace = await Boss(max_iterations=2).run(actor=actor, critic=critic)

    assert result == draft_v2
    assert trace.final_decision == "accept"
    assert trace.iterations_run == 2
    assert [it.decision_after for it in trace.iterations] == ["iterate", "accept"]
    assert actor.await_args_list[0].args[0] is None
    assert actor.await_args_list[1].args[0] == feedback_v1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("verdicts", "expected_runs"),
    [
        (["reject"], 1),
        (["needs_iteration", "needs_iteration"], 2),
    ],
    ids=["immediate_reject", "budget_exhausted"],
)
async def test_boss_synthesizes_fallback_on_reject_or_budget_exhaustion(
    verdicts: list[str],
    expected_runs: int,
) -> None:
    """
    GIVEN Critic rejecting immediately or exhausting max_iterations=2
    WHEN Boss.run executes
    THEN Boss returns final_decision='synthesize', prepends caveats, and floors confidence at 30.

    :param verdicts: Sequence of Critic verdict strings returned across rounds.
    :param expected_runs: Expected number of Boss iterations executed before synthesis.
    """
    draft = _sample_developer_estimate(confidence_pct=40)
    actor = AsyncMock(return_value=draft)
    critic = AsyncMock(side_effect=[_blocking_feedback(v) for v in verdicts])

    result, trace = await Boss(max_iterations=2).run(actor=actor, critic=critic)

    assert trace.final_decision == "synthesize"
    assert trace.iterations_run == expected_runs
    assert "Open caveats from independent review" in result.summary
    assert "missing_component" in result.summary
    assert result.confidence_pct == LOW_CONFIDENCE_THRESHOLD
