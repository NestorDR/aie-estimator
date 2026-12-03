# src/aie_estimator/dependencies/estimations_dependencies.py
"""Estimation, caching, session, and Actor-Critic-Boss dependency factories.

Composes the latency-bound online CAG and conversational estimation path—two-tier Redis caches,
``EstimationService``, ``SessionStore``, ``CompressionPolicy``, ``Critic``, ``Boss``, and
``X-User-Tier`` header parsing—isolated from offline ingestion and RAG persistence wiring.
"""

# --- Python Standard Library ---
from functools import lru_cache
from typing import Final

# --- Third Party Libraries ---
from fastapi import Depends, Header, HTTPException, status
from openai import AsyncOpenAI
import structlog

# --- App modules ---
from aie_estimator.dependencies.common_dependencies import get_settings
from aie_estimator.domain.estimations_service import EstimationService
from aie_estimator.foundation.guardrails.input import get_moderation_client
from aie_estimator.generation.agentic.boss import Boss
from aie_estimator.generation.agentic.critic import Critic
from aie_estimator.generation.cag import (
    EstimationExactCache,
    EstimationSemanticCache,
    get_exact_cache as _get_exact_cache,
    get_semantic_cache as _get_semantic_cache,
)
from aie_estimator.generation.conversation.compression.policy import CompressionPolicy
from aie_estimator.generation.conversation.store import SessionStore
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.settings import Settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()


def get_exact_cache(settings: Settings = Depends(get_settings)) -> EstimationExactCache | None:
    """
    Resolve the Tier 1 exact-match hash cache instance.

    :param settings: Injected application configuration settings.

    :return: Configured EstimationExactCache instance.
    """
    if not settings.enable_exact_cache:
        return None
    return _get_exact_cache()


def get_semantic_cache(settings: Settings = Depends(get_settings)) -> EstimationSemanticCache | None:
    """
    Resolve the Tier 2 vector similarity cache instance if enabled.

    :param settings: Injected application configuration settings.

    :return: Configured EstimationSemanticCache instance, or None if disabled or unconfigured.
    """
    if not settings.enable_semantic_cache:
        return None
    try:
        return _get_semantic_cache()
    except Exception as e:
        log.warning("semantic_cache_initialization_failed", error=str(e))
        return None


def get_compression_policy(settings: Settings = Depends(get_settings)) -> CompressionPolicy:
    """
    Construct the ``CompressionPolicy`` orchestrator configured from application settings.

    :param settings: Injected application configuration settings.

    :return: Configured ``CompressionPolicy`` instance.
    """
    return CompressionPolicy.from_settings(settings)


def get_estimation_service(
    exact_cache: EstimationExactCache | None = Depends(get_exact_cache),
    semantic_cache: EstimationSemanticCache | None = Depends(get_semantic_cache),
    moderation_client: AsyncOpenAI | None = Depends(get_moderation_client),
) -> EstimationService:
    """
    Compose the transactional EstimationService instance with its caching and moderation collaborators.

    :param exact_cache: Resolved Tier 1 exact-match hash cache.
    :param semantic_cache: Optional Tier 2 vector similarity cache.
    :param moderation_client: Optional AsyncOpenAI client for content moderation.

    :return: Fully wired EstimationService instance.
    """
    return EstimationService(
        exact_cache=exact_cache,
        semantic_cache=semantic_cache,
        moderation_client=moderation_client,
    )


def get_critic(settings: Settings = Depends(get_settings)) -> Critic:
    """
    Construct the stateless ``Critic`` service configured from application settings.

    :param settings: Injected application configuration settings.

    :return: Configured ``Critic`` instance.
    """
    return Critic(model=settings.acb_critic_model)


def get_boss(settings: Settings = Depends(get_settings)) -> Boss:
    """
    Construct the deterministic ``Boss`` orchestrator configured from application settings.

    :param settings: Injected application configuration settings.

    :return: Configured ``Boss`` instance.
    """
    return Boss(max_iterations=settings.acb_max_iterations)


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore:
    """
    Return the process-local ``SessionStore`` singleton configured from settings.

    :return: Cached ``SessionStore`` instance.
    """
    settings = get_settings()
    return SessionStore(
        max_turns=settings.session_max_turns,
        max_anchor_pairs=settings.session_max_anchor_pairs,
        ttl_seconds=settings.session_ttl_seconds,
    )


def get_caller_tier(
    x_user_tier: str | None = Header(default=None),
) -> Tier | None:
    """
    Extract optional trusted stakeholder tier from the ``X-User-Tier`` HTTP header.

    :param x_user_tier: Optional ``X-User-Tier`` header value (``developer``, ``pm``, ``executive``).

    :return: Parsed ``Tier`` enum or ``None`` if omitted.
    :raises HTTPException: HTTP 400 if ``X-User-Tier`` is provided with an unknown tier value.
    """
    if x_user_tier is None:
        return None

    normalized = x_user_tier.strip().lower()
    try:
        return Tier(normalized)
    except ValueError as e:
        # Truncate untrusted header value before logging to bound log payload size.
        log.warning("tier_header_validation_failed", raw_tier=x_user_tier[:64])
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown tier '{x_user_tier}'. Expected one of: developer, pm, executive.",
        ) from e
