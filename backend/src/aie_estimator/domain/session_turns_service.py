# src/aie_estimator/domain/session_turns_service.py
"""
Conversational session turn lifecycle: input sanitization, attachment enrichment, Actor dispatch, and post-turn memory finalization.

Separating multi-turn session orchestration from ``EstimationService`` keeps stateful
turn preparation, sliding-window compression, and ``session_turn_observed`` telemetry
independent of transactional CAG caching and Actor-Critic-Boss iteration control.
"""

# --- Python Standard Library ---
from dataclasses import dataclass
import time
from typing import Any, Final

# --- Third Party Libraries ---
from openai import AsyncOpenAI
import structlog

# --- App modules ---
from aie_estimator.domain.llm_dispatch import dispatch_and_normalize
from aie_estimator.foundation.attachments.extractor import (
    enrich_transcript,
    extract_text,
    validate_attachment_count,
)
from aie_estimator.foundation.guardrails.input import sanitize_attachment_input, sanitize_input
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.foundation.prompts.loader import (
    render_tier_estimation_prompt,
    resolve_prompt_version,
)
from aie_estimator.foundation.prompts.tier_config import TIER_CONFIG
from aie_estimator.generation.conversation.compression.policy import CompressionPolicy
from aie_estimator.generation.conversation.metadata_extractor import update_metadata
from aie_estimator.generation.conversation.models import Session, TurnObservation
from aie_estimator.generation.conversation.tier_resolver import Tier, resolve_tier
from aie_estimator.schemas.acb import CriticFeedback
from aie_estimator.schemas.estimations import (
    BaseTierEstimation,
    DetailLevel,
    OutputFormat,
    ProjectType,
)
from aie_estimator.settings import get_settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()


@dataclass(frozen=True)
class PreparedSessionTurn:
    """Validated and enriched session turn context shared across estimation pipelines."""

    enriched_transcript: str
    attachment_count: int
    attachments_total_chars: int
    attachments_truncated_chars: int
    opts: GenerationOptions
    version: str
    tier: Tier
    tier_rule: str
    response_model: type[BaseTierEstimation]
    # Captured at turn preparation start so finalization measures full end-to-end turn latency.
    t0: float


async def prepare_session_turn(
    *,
    session: Session,
    transcript: str,
    attachments: list[tuple[str, bytes]] | None,
    opts: GenerationOptions | None,
    caller_tier: Tier | None,
    tier_override: Tier | None,
    moderation_client: AsyncOpenAI | None,
) -> PreparedSessionTurn:
    """
    Validate inputs, sanitize attachments, enrich transcript, and resolve tier.

    :param session: Active conversational ``Session`` holding history and metadata.
    :param transcript: Current raw user turn transcript.
    :param attachments: Optional list of ``(filename, content)`` raw attachment pairs.
    :param opts: Optional generation options controlling model, engine, and token limits.
    :param caller_tier: Optional trusted stakeholder tier from request headers.
    :param tier_override: Optional explicit stakeholder tier override.
    :param moderation_client: Optional ``AsyncOpenAI`` client used for moderation guardrails.

    :return: Prepared turn context ready for prompt rendering and LLM dispatch.
    :raises ValueError: If ``transcript`` is blank.
    :raises AttachmentExtractionError: If attachment count, extension, byte size, or parsing fails.
    :raises InputGuardrailViolation: If input guardrails reject ``transcript`` or attachment content.
    """
    if not transcript or not transcript.strip():
        raise ValueError("transcript must be provided.")

    raw_attachments = attachments or []
    validate_attachment_count(len(raw_attachments))
    await sanitize_input(transcript, openai_client=moderation_client)

    extracted_pairs: list[tuple[str, str]] = []
    extract_truncated_chars = 0
    for filename, content in raw_attachments:
        extracted_text, file_truncated_chars = extract_text(filename=filename, content=content)
        extract_truncated_chars += file_truncated_chars
        sanitized_text = await sanitize_attachment_input(
            extracted_text,
            openai_client=moderation_client,
        )
        # Skip blank attachments so empty <attachment> XML blocks do not pollute session history.
        if sanitized_text:
            extracted_pairs.append((filename, sanitized_text))

    enriched_transcript, attachments_total_chars, turn_truncated_chars = enrich_transcript(
        transcript=transcript,
        attachments=extracted_pairs,
    )

    effective_opts = opts or GenerationOptions()
    version = resolve_prompt_version(get_settings().conversational_prompt_version)
    tier, tier_rule = resolve_tier(
        transcript=enriched_transcript,
        metadata=session.metadata,
        caller_tier=caller_tier,
        override=tier_override,
    )
    return PreparedSessionTurn(
        enriched_transcript=enriched_transcript,
        attachment_count=len(extracted_pairs),
        attachments_total_chars=attachments_total_chars,
        attachments_truncated_chars=extract_truncated_chars + turn_truncated_chars,
        opts=effective_opts,
        version=version,
        tier=tier,
        tier_rule=tier_rule,
        response_model=TIER_CONFIG[tier].schema,
        t0=time.perf_counter(),
    )


async def dispatch_session_actor_turn(
    *,
    session: Session,
    prepared: PreparedSessionTurn,
    project_type: ProjectType,
    detail_level: DetailLevel,
    output_format: OutputFormat,
    critic_feedback: CriticFeedback | None = None,
) -> dict[str, Any]:
    """
    Render tier-adaptive conversational prompts and dispatch one Actor turn.

    :param session: Active conversational ``Session`` holding history and metadata.
    :param prepared: Prepared turn context with enriched transcript and resolved tier.
    :param project_type: Target project domain category.
    :param detail_level: Desired breakdown depth.
    :param output_format: Desired presentation layout.
    :param critic_feedback: Optional ``CriticFeedback`` for Actor revision passes.

    :return: Normalized response dictionary containing scope-filtered tier estimate.
    :raises LLMProviderError: If provider execution fails or returns an unexpected type.
    """
    system_prompt, user_prompt = render_tier_estimation_prompt(
        description=prepared.enriched_transcript,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
        tier=prepared.tier,
        metadata=session.metadata,
        conversation_summary=session.history.summary,
        anchored_turns=session.history.anchors,
        version=prepared.version,
        critic_feedback=critic_feedback,
    )
    # Send prior history plus the rendered turn via messages= and clear user_prompt to avoid duplicating user text.
    turns = [*session.history.to_messages(), {"role": "user", "content": user_prompt}]
    return await dispatch_and_normalize(
        system_prompt=system_prompt,
        opts=prepared.opts,
        version=prepared.version,
        tier=prepared.tier,
        tier_rule=prepared.tier_rule,
        response_model=prepared.response_model,
        user_prompt=None,
        messages=turns,
    )


async def finalize_session_turn(
    *,
    session: Session,
    prepared: PreparedSessionTurn,
    response: dict[str, Any],
    compression_policy: CompressionPolicy,
) -> None:
    """
    Persist turn in session history, run post-turn memory updates, and emit turn telemetry.

    :param session: Active conversational ``Session`` to update.
    :param prepared: Prepared turn context with enriched transcript and timing baseline.
    :param response: Read-only normalized generation response dictionary.
    :param compression_policy: History compression policy applied after appending the turn.
    """
    structured_result: BaseTierEstimation = response["result"]
    session.turn_index += 1
    session.last_tier = prepared.tier.value
    session.last_tier_rule = prepared.tier_rule
    session.history.append(user=prepared.enriched_transcript, assistant=structured_result.model_dump_json())

    compression_outcome = await compression_policy.apply(session.history)
    metadata_outcome = await update_metadata(
        previous=session.metadata,
        transcript=prepared.enriched_transcript,
        result=structured_result,
        opts=prepared.opts,
    )
    session.metadata = metadata_outcome.metadata

    preprocessing_input_tokens = metadata_outcome.input_tokens + compression_outcome.input_tokens
    preprocessing_output_tokens = metadata_outcome.output_tokens + compression_outcome.output_tokens

    base_cost = response.get("cost_usd")
    extra_costs = [cost for cost in (metadata_outcome.cost_usd, compression_outcome.cost_usd) if cost is not None]
    # Preserve None when primary generation lacks pricing rather than reporting partial auxiliary cost.
    turn_cost_usd = round(base_cost + sum(extra_costs), 6) if base_cost is not None else None

    usage = response["usage"]
    observation = TurnObservation(
        turn_index=session.turn_index,
        session_id=session.session_id,
        enriched_transcript_chars=len(prepared.enriched_transcript),
        attachments_total_chars=prepared.attachments_total_chars,
        attachments_truncated_chars=prepared.attachments_truncated_chars,
        messages_in_window=len(session.history.messages),
        anchors_count=len(session.history.anchors),
        summary_chars=len(session.history.summary) if session.history.summary else 0,
        tokens_in=usage.get("input_tokens", 0) + preprocessing_input_tokens,
        tokens_out=usage.get("output_tokens", 0) + preprocessing_output_tokens,
        cost_usd=turn_cost_usd,
        latency_ms=int((time.perf_counter() - prepared.t0) * 1000),
        cache_hit_kind="none",
        last_resolved_tier=prepared.tier.value,
    )
    session.last_turn_observed = observation
    log.info("session_turn_observed", **observation.model_dump())


async def run_session_estimation(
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
    moderation_client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """
    Execute a single-pass multi-turn conversational estimation bypassing Tier 1 and Tier 2 caches.

    :param session: Active conversational ``Session`` holding history and distilled metadata.
    :param transcript: Current raw user turn transcript.
    :param project_type: Target project domain category.
    :param detail_level: Desired breakdown depth.
    :param output_format: Desired presentation layout.
    :param compression_policy: History compression policy applied after appending the turn.
    :param attachments: Optional list of ``(filename, content)`` raw attachment pairs.
    :param opts: Optional generation options controlling model, engine, and token limits.
    :param caller_tier: Optional trusted stakeholder tier from request headers.
    :param tier_override: Optional explicit stakeholder tier override.
    :param moderation_client: Optional ``AsyncOpenAI`` client used for moderation guardrails.

    :return: Normalized response dictionary with ``cached=False``.
    :raises AttachmentExtractionError: If attachment count, extension, byte size, or parsing fails.
    :raises InputGuardrailViolation: If input guardrails reject ``transcript`` or attachment content.
    :raises LLMProviderError: If any LLM provider invocation fails.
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

    log.info(
        "estimation_session_started",
        session_id=session.session_id,
        tier=prepared.tier.value,
        tier_rule=prepared.tier_rule,
        history_messages=len(session.history.messages),
        metadata_is_empty=session.metadata.is_empty(),
        transcript_chars=len(transcript),
        enriched_transcript_chars=len(prepared.enriched_transcript),
        attachment_count=prepared.attachment_count,
    )

    response = await dispatch_session_actor_turn(
        session=session,
        prepared=prepared,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
    )

    await finalize_session_turn(
        session=session,
        prepared=prepared,
        response=response,
        compression_policy=compression_policy,
    )
    log.info(
        "estimation_session_completed",
        session_id=session.session_id,
        tier=prepared.tier.value,
    )
    return response
