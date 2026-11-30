# tests/domain/test_acb_orchestrator_service.py
"""Unit tests for the domain Actor-Critic-Boss orchestrator and telemetry aggregator."""

# --- Python Standard Library ---
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.domain.acb_orchestrator_service import (
    aggregate_acb_telemetry,
    run_session_estimation_acb,
)
from aie_estimator.generation.agentic.boss import Boss
from aie_estimator.generation.agentic.critic import Critic, CriticOutcome
from aie_estimator.generation.conversation.compression.policy import CompressionPolicy
from aie_estimator.generation.conversation.metadata_extractor import MetadataExtractionOutcome
from aie_estimator.generation.conversation.models import ProjectMetadata, Session
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.schemas.acb import CriticFeedback, CriticIssue
from aie_estimator.schemas.estimations import (
    DetailLevel,
    OutputFormat,
    Phase,
    PmEstimation,
    ProjectType,
    TeamComposition,
)
from aie_estimator.settings import get_settings
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE


def _pm_estimate(summary: str, confidence_pct: int = 85) -> PmEstimation:
    """
    Build a minimal valid PmEstimation for ACB orchestrator tests.

    :param summary: Summary text for the PM estimation.
    :param confidence_pct: Confidence percentage for the estimate.

    :return: Validated ``PmEstimation`` instance.
    """
    return PmEstimation(
        summary=summary,
        confidence_pct=confidence_pct,
        phases=[Phase(name="Build", duration_weeks=4, cost_eur=12000, summary="Core API delivery.")],
        total_duration_weeks=4,
        total_cost_eur=12000,
        team_composition=TeamComposition(developers=2, designers=0, qa_engineers=1, tech_lead=True),
    )


def _llm_payload(
    result: Any,
    *,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float | None,
) -> dict[str, Any]:
    """
    Build a mock ``call_llm`` return dictionary for Actor or Critic calls.

    :param result: Structured Pydantic result returned by the LLM.
    :param input_tokens: Input token count for the call.
    :param output_tokens: Output token count for the call.
    :param cost_usd: Optional USD cost for the call.

    :return: Normalized mock response dictionary.
    """
    return {
        "result": result,
        "model": DEFAULT_FAST_PROFILE,
        "provider": "litellm",
        "cost_usd": cost_usd,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def _two_round_acb_mocks() -> tuple[PmEstimation, AsyncMock, AsyncMock]:
    """
    Build shared two-iteration Actor and Critic ``AsyncMock`` sequences.

    :return: Tuple of ``(final_draft, actor_calls_mock, critic_calls_mock)``.
    """
    draft_v1 = _pm_estimate("Draft v1 missing QA.", confidence_pct=72)
    draft_v2 = _pm_estimate("Draft v2 with QA included.", confidence_pct=88)
    feedback_v1 = CriticFeedback(
        verdict="needs_iteration",
        issues=[
            CriticIssue(
                category="missing_component",
                severity="major",
                field_path="phases",
                description="QA phase is missing.",
                suggested_fix="Include QA effort in the build phase.",
            )
        ],
        confidence_in_review=85,
    )
    feedback_v2 = CriticFeedback(verdict="accept", issues=[], confidence_in_review=92)
    actor_calls = AsyncMock(
        side_effect=[
            _llm_payload(draft_v1, input_tokens=300, output_tokens=150, cost_usd=0.0010),
            _llm_payload(draft_v2, input_tokens=350, output_tokens=160, cost_usd=0.0012),
        ]
    )
    critic_calls = AsyncMock(
        side_effect=[
            _llm_payload(feedback_v1, input_tokens=200, output_tokens=80, cost_usd=0.0005),
            _llm_payload(feedback_v2, input_tokens=210, output_tokens=50, cost_usd=0.0004),
        ]
    )
    return draft_v2, actor_calls, critic_calls


@pytest.mark.parametrize(
    ("actor_costs", "critic_costs", "expected_cost"),
    [
        ([0.001, 0.002], [0.0003], 0.0033),
        ([0.001, None], [0.0003], None),
    ],
    ids=["all_actor_calls_priced", "unpriced_actor_call_preserves_none"],
)
def test_aggregate_acb_telemetry_sums_tokens_and_preserves_none_cost(
    actor_costs: list[float | None],
    critic_costs: list[float | None],
    expected_cost: float | None,
) -> None:
    """
    GIVEN Actor response dictionaries and CriticOutcome records
    WHEN aggregate_acb_telemetry runs
    THEN tokens are summed and cost_usd is None if any Actor call lacks pricing.

    :param actor_costs: Per-round Actor cost values.
    :param critic_costs: Per-round Critic cost values.
    :param expected_cost: Expected aggregated USD cost or None.
    """
    actor_results: list[dict[str, Any]] = [
        {"usage": {"input_tokens": 100, "output_tokens": 40}, "cost_usd": cost}
        for cost in actor_costs
    ]
    critic_outcomes = [
        CriticOutcome(
            feedback=CriticFeedback(verdict="accept", issues=[], confidence_in_review=90),
            input_tokens=50,
            output_tokens=20,
            cost_usd=cost,
        )
        for cost in critic_costs
    ]

    usage, total_cost = aggregate_acb_telemetry(
        actor_results=actor_results,
        critic_outcomes=critic_outcomes,
    )

    assert usage == {"input_tokens": 250, "output_tokens": 100, "total_tokens": 350}
    if expected_cost is None:
        assert total_cost is None
    else:
        assert total_cost == pytest.approx(expected_cost)


@pytest.mark.anyio
async def test_run_session_estimation_acb_iterates_and_aggregates_telemetry() -> None:
    """
    GIVEN an Actor draft with a major defect on round 0 and a clean revision on round 1
    WHEN run_session_estimation_acb executes
    THEN Boss iterates once, aggregates Actor + Critic + metadata tokens/costs, and records only the final turn.
    """
    session = Session(session_id="test-session-acb-1")
    draft_v2, actor_calls, critic_calls = _two_round_acb_mocks()
    metadata_mock = AsyncMock(
        return_value=MetadataExtractionOutcome(
            metadata=ProjectMetadata(project_name="B2B Platform"),
            input_tokens=90,
            output_tokens=30,
            cost_usd=0.0002,
        )
    )

    with (
        patch("aie_estimator.domain.llm_dispatch.call_llm", new=actor_calls),
        patch("aie_estimator.generation.agentic.critic.call_llm", new=critic_calls),
        patch("aie_estimator.domain.session_turns_service.update_metadata", new=metadata_mock),
    ):
        response = await run_session_estimation_acb(
            session=session,
            transcript="Estimate a multi-tenant B2B platform with QA.",
            project_type=ProjectType.WEB_SAAS,
            detail_level=DetailLevel.MEDIUM,
            output_format=OutputFormat.PHASES_TABLE,
            compression_policy=CompressionPolicy.from_settings(get_settings()),
            tier_override=Tier.PM,
            critic=Critic(model=DEFAULT_FAST_PROFILE),
            boss=Boss(max_iterations=2),
        )

    assert response["result"] == draft_v2
    assert response["boss_trace"].final_decision == "accept"
    assert response["boss_trace"].iterations_run == 2
    assert response["usage"] == {"input_tokens": 1060, "output_tokens": 440, "total_tokens": 1500}
    assert response["cost_usd"] == pytest.approx(0.0031)
    assert len(session.history.messages) == 2
    assert "Draft v2 with QA included." in session.history.messages[1].content
    second_actor_messages = actor_calls.await_args_list[1].kwargs["messages"]
    assert "<critic_feedback>" in second_actor_messages[-1]["content"]

    obs = session.last_turn_observed
    assert obs is not None
    assert session.turn_index == 1
    assert obs.turn_index == 1


@pytest.mark.anyio
async def test_run_session_estimation_acb_logs_per_dispatch_latency_and_trimmed_completion() -> None:
    """
    GIVEN a two-iteration ACB turn
    WHEN run_session_estimation_acb completes
    THEN estimation_generation_completed logs per-dispatch latency and estimation_acb_completed emits lifecycle fields.
    """
    session = Session(session_id="test-session-acb-logs")
    _, actor_calls, critic_calls = _two_round_acb_mocks()
    metadata_mock = AsyncMock(return_value=MetadataExtractionOutcome(metadata=ProjectMetadata()))
    log_spy = MagicMock()
    fake_time = SimpleNamespace(perf_counter=MagicMock(side_effect=[10.0, 11.0, 11.125, 15.0, 15.25, 16.5]))

    with (
        patch("aie_estimator.domain.llm_dispatch.call_llm", new=actor_calls),
        patch("aie_estimator.generation.agentic.critic.call_llm", new=critic_calls),
        patch("aie_estimator.domain.session_turns_service.update_metadata", new=metadata_mock),
        patch("aie_estimator.domain.llm_dispatch.log.info", new=log_spy),
        patch("aie_estimator.domain.acb_orchestrator_service.log.info", new=log_spy),
        patch("aie_estimator.domain.session_turns_service.time", new=fake_time),
        patch("aie_estimator.domain.llm_dispatch.time", new=fake_time),
    ):
        await run_session_estimation_acb(
            session=session,
            transcript="Estimate a multi-tenant B2B platform with QA.",
            project_type=ProjectType.WEB_SAAS,
            detail_level=DetailLevel.MEDIUM,
            output_format=OutputFormat.PHASES_TABLE,
            compression_policy=CompressionPolicy.from_settings(get_settings()),
            tier_override=Tier.PM,
            critic=Critic(model=DEFAULT_FAST_PROFILE),
            boss=Boss(max_iterations=2),
        )

    generation_calls = [
        call for call in log_spy.call_args_list if call.args == ("estimation_generation_completed",)
    ]
    assert [call.kwargs["latency_ms"] for call in generation_calls] == [125, 250]

    assert session.last_turn_observed is not None
    assert session.last_turn_observed.latency_ms == 6500

    acb_completed_calls = [
        call for call in log_spy.call_args_list if call.args == ("estimation_acb_completed",)
    ]
    assert len(acb_completed_calls) == 1
    assert acb_completed_calls[0].kwargs == {
        "session_id": session.session_id,
        "tier": "pm",
        "final_decision": "accept",
        "iterations_run": 2,
    }
