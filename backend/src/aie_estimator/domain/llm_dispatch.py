# src/aie_estimator/domain/llm_dispatch.py
"""
Shared LLM provider dispatch, structured output validation, and scope-filtering helper.

Centralizes single-turn and multi-turn ``call_llm`` invocations so transactional,
conversational, and Actor-Critic-Boss estimation flows share identical error mapping,
output guardrail enforcement, and ``estimation_generation_*`` telemetry.
"""

# --- Python Standard Library ---
import time
from typing import Any, Final

# --- Third Party Libraries ---
from pydantic import ValidationError
import structlog

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.guardrails.output import enforce_scope_response
from aie_estimator.foundation.llm import GenerationOptions, call_llm
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.schemas.estimations import BaseTierEstimation

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()


async def dispatch_and_normalize(
    *,
    system_prompt: str,
    opts: GenerationOptions,
    version: str,
    tier: Tier,
    tier_rule: str,
    response_model: type[BaseTierEstimation],
    user_prompt: str | None = None,
    messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Dispatch single-turn or multi-turn prompt payload to ``call_llm`` and normalize response telemetry.

    :param system_prompt: Rendered system instructions string.
    :param opts: Generation options for provider execution.
    :param version: Resolved prompt version identifier.
    :param tier: Resolved stakeholder tier.
    :param tier_rule: Tier resolution rule identifier.
    :param response_model: Target Pydantic schema class for structured output.
    :param user_prompt: Single-turn user prompt string, or ``None`` when ``messages`` is passed.
    :param messages: Multi-turn sequence of non-system turn dictionaries.

    :return: Normalized response dictionary containing scope-filtered tier estimate.
    :raises LLMProviderError: If provider execution fails or returns an invalid result type.
    """
    model = opts.effective_model
    provider = opts.provider
    call_t0 = time.perf_counter()

    log.info(
        "estimation_generation_started",
        engine=opts.engine,
        provider=provider,
        model=model,
        tier=tier.value,
        tier_rule=tier_rule,
        max_tokens=opts.max_tokens,
        reasoning_effort=opts.reasoning_effort,
    )

    try:
        response = await call_llm(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            opts=opts,
            messages=messages,
            response_model=response_model,
        )
    except LLMProviderError:
        raise
    except Exception as e:
        log.exception(
            "estimation_generation_failed",
            provider=provider,
            model=model,
            tier=tier.value,
            error=repr(e),
            engine=opts.engine,
        )
        raise LLMProviderError(f"LLM call failed: {e}") from e

    # Providers or test doubles may return either a pre-parsed Pydantic model or a raw dict; normalize both.
    raw_result = response.get("result")
    if isinstance(raw_result, response_model):
        structured_result = raw_result
    else:
        try:
            structured_result = response_model.model_validate(raw_result)
        except ValidationError as e:
            raise LLMProviderError(f"Unexpected result type from provider: {type(raw_result)}") from e

    # Output guardrail (filter): normalises low-confidence answers.
    structured_result = enforce_scope_response(structured_result)
    response["result"] = structured_result
    response["tier"] = tier
    response["tier_rule"] = tier_rule
    response["prompt_version"] = version
    response["latency_ms"] = int((time.perf_counter() - call_t0) * 1000)
    response["cached"] = False

    log.info(
        "estimation_generation_completed",
        engine=opts.engine,
        provider=provider,
        model=model,
        tier=tier.value,
        tier_rule=tier_rule,
        schema=response_model.__name__,
        latency_ms=response["latency_ms"],
        cost_usd=response.get("cost_usd"),
        usage=response.get("usage"),
        confidence_pct=structured_result.confidence_pct,
    )

    return response
