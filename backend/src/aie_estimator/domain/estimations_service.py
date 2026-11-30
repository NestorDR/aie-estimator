# src/aie_estimator/domain/estimations_service.py
"""
Transactional software project estimation service using Context-Augmented Generation (CAG).

Evaluates Tier 1 exact-match hash caching and Tier 2 semantic vector caching before
rendering versioned tier-adaptive prompt templates and dispatching to ``llm_dispatch``.
"""

# --- Python Standard Library ---
import time
from typing import Any, Final

# --- Third Party Libraries ---
from openai import AsyncOpenAI
import structlog

# --- App modules ---
from aie_estimator.domain.llm_dispatch import dispatch_and_normalize
from aie_estimator.foundation.guardrails.input import sanitize_input
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.foundation.prompts.loader import (
    render_tier_estimation_prompt,
    resolve_prompt_version,
)
from aie_estimator.foundation.prompts.tier_config import TIER_CONFIG
from aie_estimator.generation.cag import EstimationExactCache, EstimationSemanticCache
from aie_estimator.generation.conversation.tier_resolver import Tier, resolve_tier
from aie_estimator.schemas.estimations import BaseTierEstimation, EstimationRequest
from aie_estimator.settings import get_settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()


class EstimationService:
    """
    Coordinate the transactional software project estimation workflow using multirole prompts.

    Evaluates Tier 1 exact-match hash cache and Tier 2 semantic vector cache before
    rendering prompt templates and dispatching to LLM providers.
    """

    def __init__(
        self,
        exact_cache: EstimationExactCache | None = None,
        semantic_cache: EstimationSemanticCache | None = None,
        moderation_client: AsyncOpenAI | None = None,
    ) -> None:
        """
        Initialize the EstimationService with caching and moderation collaborators.

        :param exact_cache: Optional Tier 1 exact-match hash cache instance.
        :param semantic_cache: Optional Tier 2 semantic vector cache instance.
        :param moderation_client: Optional AsyncOpenAI client used for moderation guardrails.
        """
        self.exact_cache: Final[EstimationExactCache | None] = exact_cache
        self.semantic_cache: Final[EstimationSemanticCache | None] = semantic_cache
        self.moderation_client: Final[AsyncOpenAI | None] = moderation_client

    async def generate_estimation(
        self,
        request: EstimationRequest,
        opts: GenerationOptions | None = None,
        caller_tier: Tier | None = None,
    ) -> dict[str, Any]:
        """
        Coordinate the end-to-end software project estimation workflow using tier-adaptive prompts.

        Evaluates Tier 1 exact-match hash cache and Tier 2 semantic vector cache before
        rendering prompt templates and dispatching to LLM providers.

        :param request: Validated EstimationRequest containing project description and preferences.
        :param opts: Optional generation options controlling model selection, engine, and token limits.
        :param caller_tier: Optional trusted stakeholder tier propagated from HTTP headers.

        :return: Response dictionary containing validated tier result, tier metadata, model metadata, token usage, latency, prompt_version, and cache hit indicator.
        :raises InputGuardrailViolation: If input guardrails reject the prompt.
        :raises LLMProviderError: If any LLM provider invocation encounters an error.
        :raises ValueError: If request or request.description is empty.
        """
        if not request or not request.description or not request.description.strip():
            raise ValueError("request.description must be provided.")

        # Input guardrails — raises InputGuardrailViolation on rejection.
        await sanitize_input(request.description, openai_client=self.moderation_client)

        if opts is None:
            opts = GenerationOptions(model=request.model, engine=request.engine)

        version = resolve_prompt_version(get_settings().active_prompt_version)
        tier, tier_rule = resolve_tier(
            transcript=request.description,
            caller_tier=caller_tier,
            override=request.tier,
        )
        tier_config = TIER_CONFIG[tier]
        t0 = time.perf_counter()

        model = opts.effective_model
        provider = opts.provider

        # Tier 1: Exact-match cache lookup.
        exact_cache_key = None
        if self.exact_cache is not None:
            exact_cache_key = EstimationExactCache.make_key(
                request=request,
                prompt_version=version,
                opts=opts,
                tier=tier,
            )

            cached_response = await self.exact_cache.get(exact_cache_key)
            if cached_response is not None:
                cached_response["latency_ms"] = int((time.perf_counter() - t0) * 1000)
                cached_response["cached"] = True
                cached_response["prompt_version"] = version
                cached_response["tier"] = tier
                cached_response["tier_rule"] = tier_rule
                if isinstance(cached_response.get("result"), dict):
                    cached_response["result"] = tier_config.schema.model_validate(cached_response["result"])
                log.info(
                    "estimation_cache_hit",
                    kind="exact",
                    tier=tier.value,
                    model=model,
                    latency_ms=cached_response["latency_ms"],
                )
                return cached_response

        # Tier 2: Semantic vector cache lookup (evaluated on exact-match miss).
        if self.semantic_cache is not None:
            semantic_hit = await self.semantic_cache.lookup(
                request,
                version,
                tier=tier,
                response_model=tier_config.schema,
            )
            if semantic_hit is not None:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                log.info(
                    "estimation_cache_hit",
                    kind="semantic",
                    tier=tier.value,
                    model=model,
                    latency_ms=latency_ms,
                )
                return {
                    "result": semantic_hit,
                    "tier": tier,
                    "tier_rule": tier_rule,
                    "cached": True,
                    "prompt_version": version,
                    "model": model,
                    "provider": provider,
                    "cost_usd": 0.0,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                    "latency_ms": latency_ms,
                }

        # Lazy prompt template rendering (executed only on cache miss before LLM call).
        system_prompt, user_prompt = render_tier_estimation_prompt(
            description=request.description,
            project_type=request.project_type,
            detail_level=request.detail_level,
            output_format=request.output_format,
            tier=tier,
            version=version,
        )

        response = await dispatch_and_normalize(
            system_prompt=system_prompt,
            opts=opts,
            version=version,
            tier=tier,
            tier_rule=tier_rule,
            response_model=tier_config.schema,
            user_prompt=user_prompt,
        )

        # Dual-write: cache validated payload in both Tier 1 exact-match and Tier 2 semantic caches.
        structured_result: BaseTierEstimation = response["result"]

        if self.exact_cache is not None and exact_cache_key is not None:
            cache_value = {
                **response,
                "tier": tier.value,
                "result": structured_result.model_dump(mode="json"),
            }
            await self.exact_cache.set(exact_cache_key, cache_value)

        if self.semantic_cache is not None:
            await self.semantic_cache.store(request, structured_result, version, tier=tier)

        return response
