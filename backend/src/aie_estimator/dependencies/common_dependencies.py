# src/aie_estimator/dependencies/common_dependencies.py
"""Shared configuration and external LLM client factories for FastAPI dependency injection.

Centralizes ``Settings`` resolution and process-cached ``AsyncOpenAI`` / ``AsyncAnthropic``
clients so domain-specific dependency modules share one credential and retry boundary without
circular imports.
"""

# --- Python Standard Library ---
from functools import lru_cache

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

# --- App modules ---
from aie_estimator.settings import Settings, get_settings as _get_settings


def get_settings() -> Settings:
    """
    Retrieve the cached application-wide Settings singleton for FastAPI dependency wiring.

    :return: Application Settings singleton instance.
    """
    return _get_settings()


@lru_cache(maxsize=1)
def get_openai_client() -> AsyncOpenAI | None:
    """
    Return the cached ``AsyncOpenAI`` client for RAG embeddings when ``openai_api_key`` is configured.

    Disables SDK-level retries (``max_retries=0``) so ``OpenAIEmbedder`` owns retry timing and logging.

    :return: Cached ``AsyncOpenAI`` client, or ``None`` if the API key is unset or empty.
    """
    settings = get_settings()
    api_key = settings.openai_api_key.get_secret_value().strip() if settings.openai_api_key else ""
    if not api_key:
        return None
    # AsyncOpenAI already retries 429/5xx with jitter + Retry-After (default max_retries=2).
    # Set max_retries=0 so SDK retries do not nest with OpenAIEmbedder's explicit (1s, 2s, 4s)
    # backoff loop (required for s07.0 parity and structured `embedding_batch_rate_limit_hit` logs).
    return AsyncOpenAI(api_key=api_key, max_retries=0)


@lru_cache(maxsize=1)
def get_anthropic_client() -> AsyncAnthropic | None:
    """
    Return the cached ``AsyncAnthropic`` client when ``anthropic_api_key`` is configured.

    :return: Cached ``AsyncAnthropic`` client, or ``None`` if the API key is unset or empty.
    """
    settings = get_settings()
    api_key = settings.anthropic_api_key.get_secret_value().strip() if settings.anthropic_api_key else ""
    if not api_key:
        return None
    return AsyncAnthropic(api_key=api_key, max_retries=2)
