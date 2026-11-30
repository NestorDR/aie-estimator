# src/aie_estimator/domain/acb_orchestrator_service.py
"""
Actor-Critic-Boss (ACB) conversational estimation orchestrator and telemetry aggregator.

Coordinates iterative Actor generation and Critic auditing via ``Boss.run(...)`` while
reusing ``session_turns_service`` preparation and finalization so only the final accepted or
synthesized estimate is persisted to ``session.history``.
"""

# --- Python Standard Library ---
from typing import Any, Final

# --- Third Party Libraries ---
from openai import AsyncOpenAI
import structlog

# --- App modules ---
from aie_estimator.domain.session_turns_service import (
    dispatch_session_actor_turn,
    finalize_session_turn,
    prepare_session_turn,
)
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.generation.agentic.boss import Boss
from aie_estimator.generation.agentic.critic import Critic, CriticOutcome
from aie_estimator.generation.conversation.compression.policy import CompressionPolicy
from aie_estimator.generation.conversation.models import Session
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.schemas.acb import CriticFeedback
from aie_estimator.schemas.estimations import (
    BaseTierEstimation,
    DetailLevel,
    OutputFormat,
    ProjectType,
)
from aie_estimator.settings import get_settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()


def aggregate_acb_telemetry(
    *,
    actor_results: list[dict[str, Any]],
    critic_outcomes: list[CriticOutcome],
) -> tuple[dict[str, int], float | None]:
    """
    Sum token usage and USD costs across Actor and Critic calls, preserving ``None`` if any Actor call is unpriced.

    :param actor_results: Response dictionaries from every Actor invocation in the loop.
    :param critic_outcomes: ``CriticOutcome`` records from every Critic invocation in the loop.

    :return: Tuple of aggregated ``usage`` dictionary and total ``cost_usd`` (or ``None``).
    """
    input_tokens = sum(res["usage"].get("input_tokens", 0) for res in actor_results)
    output_tokens = sum(res["usage"].get("output_tokens", 0) for res in actor_results)
    input_tokens += sum(outcome.input_tokens for outcome in critic_outcomes)
    output_tokens += sum(outcome.output_tokens for outcome in critic_outcomes)

    # Preserve None if any Actor call lacks pricing so callers never receive understated partial costs.
    if any(res.get("cost_usd") is None for res in actor_results):
        total_cost = None
    else:
        costs = [res["cost_usd"] for res in actor_results]
        costs.extend(outcome.cost_usd for outcome in critic_outcomes if outcome.cost_usd is not None)
        total_cost = round(sum(costs), 6) if costs else None

    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return usage, total_cost


async def run_session_estimation_acb(
    *,
    session: Session,
    transcript: str,
    project_type: ProjectType,
    detail_level: DetailLevel,
    output_format: OutputFormat,
    compression_policy: CompressionPolicy,
    attachments: list[tuple[str, bytes]] | None = None,
    opts: GenerationOptions | None = None,
    caller_tier: Tier | None = None,
    tier_override: Tier | None = None,
    critic: Critic | None = None,
    boss: Boss | None = None,
    moderation_client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """
    Execute a bounded Actor-Critic-Boss conversational estimation turn.

    :param session: Active conversational ``Session`` holding history and distilled metadata.
    :param transcript: Current raw user turn transcript.
    :param project_type: Target project domain category.
    :param detail_level: Desired breakdown depth.
    :param output_format: Desired presentation layout.
    :param compression_policy: History compression policy applied after appending the final turn.
    :param attachments: Optional list of ``(filename, content)`` raw attachment pairs.
    :param opts: Optional generation options controlling model, engine, and token limits.
    :param caller_tier: Optional trusted stakeholder tier from request headers.
    :param tier_override: Optional explicit stakeholder tier override.
    :param critic: Optional injected ``Critic`` service (defaults from settings).
    :param boss: Optional injected ``Boss`` orchestrator (defaults from settings).
    :param moderation_client: Optional ``AsyncOpenAI`` client used for moderation guardrails.

    :return: Normalized response dictionary including ``boss_trace`` and aggregated telemetry.
    :raises AttachmentExtractionError: If attachment count, extension, byte size, or parsing fails.
    :raises InputGuardrailViolation: If input guardrails reject ``transcript`` or attachment content.
    :raises LLMProviderError: If any Actor LLM provider invocation fails.
    :raises ValueError: If ``transcript`` is blank.
    """
    prepared = await prepare_session_turn(
        session=session,
        transcript=transcript,
        attachments=attachments,
        opts=opts,
        caller_tier=caller_tier,
        tier_override=tier_override,
        moderation_client=moderation_client,
    )
    settings = get_settings()
    effective_critic = critic or Critic(model=settings.acb_critic_model)
    effective_boss = boss or Boss(max_iterations=settings.acb_max_iterations)

    log.info(
        "estimation_acb_started",
        session_id=session.session_id,
        tier=prepared.tier.value,
        tier_rule=prepared.tier_rule,
        max_iterations=effective_boss.max_iterations,
        critic_model=effective_critic.model,
        history_messages=len(session.history.messages),
        attachment_count=prepared.attachment_count,
    )

    actor_responses: list[dict[str, Any]] = []
    critic_outcomes: list[CriticOutcome] = []

    async def _actor(feedback: CriticFeedback | None) -> BaseTierEstimation:
        """
        Execute one Actor generation pass with optional Critic revision feedback.

        :param feedback: Optional structured ``CriticFeedback`` from the previous round.

        :return: Validated and scope-filtered tier estimation candidate.
        """
        actor_response = await dispatch_session_actor_turn(
            session=session,
            prepared=prepared,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
            critic_feedback=feedback,
        )
        actor_responses.append(actor_response)
        return actor_response["result"]

    async def _critic(candidate: BaseTierEstimation) -> CriticFeedback:
        """
        Audit one Actor candidate estimation and record Critic telemetry.

        :param candidate: Structured tier estimation candidate to audit.

        :return: Structured ``CriticFeedback`` verdict for Boss governance.
        """
        outcome = await effective_critic.review(
            transcript=prepared.enriched_transcript,
            metadata=session.metadata,
            tier=prepared.tier,
            result=candidate,
            opts=prepared.opts,
        )
        critic_outcomes.append(outcome)
        return outcome.feedback

    final_structured, boss_trace = await effective_boss.run(actor=_actor, critic=_critic)

    aggregated_usage, aggregated_cost = aggregate_acb_telemetry(
        actor_results=actor_responses,
        critic_outcomes=critic_outcomes,
    )
    # Reuse the last Actor payload for model/provider metadata while overriding result, usage, and cost with Boss-governed totals.
    final_response = dict(actor_responses[-1])
    final_response["result"] = final_structured
    final_response["usage"] = aggregated_usage
    final_response["cost_usd"] = aggregated_cost
    final_response["boss_trace"] = boss_trace

    await finalize_session_turn(
        session=session,
        prepared=prepared,
        response=final_response,
        compression_policy=compression_policy,
    )
    log.info(
        "estimation_acb_completed",
        session_id=session.session_id,
        tier=prepared.tier.value,
        final_decision=boss_trace.final_decision,
        iterations_run=boss_trace.iterations_run,
    )
    return final_response
