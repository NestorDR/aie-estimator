# src/aie_estimator/foundation/llm/pricing.py
"""
Catalog-backed USD cost estimation for chat, embedding, and prompt-cached LLM calls.

Centralizes per-million-token pricing and Anthropic ephemeral cache multipliers
so callers never hardcode provider rates inside business or chunking modules.
"""

# --- Python Standard Library ---
from typing import Final

# Anthropic ephemeral prompt-cache multipliers relative to base input token price.
_ANTHROPIC_CACHE_WRITE_MULTIPLIER: Final[float] = 1.25
_ANTHROPIC_CACHE_READ_MULTIPLIER: Final[float] = 0.10

# Cost per 1M tokens in USD. Update as vendor pricing changes.
MODEL_COSTS: Final[dict[str, dict[str, float]]] = {
    # OpenAI - https://openai.com/business/pricing/#api
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
    # OpenAI Embeddings - https://developers.openai.com/api/docs/models/text-embedding-3-small
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    # Anthropic - https://platform.claude.com/docs/en/about-claude/pricing
    "claude-haiku-5-5": {"input": 0.25, "output": 1.25},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    # Google - https://ai.google.dev/gemini-api/docs/pricing
    "gemini-3.5-flash-lite": {"input": 0.15, "output": 0.125},
    "gemini-3.8-flash": {"input": 0.375, "output": 1.875},
}


def _resolve_model_costs(model: str) -> dict[str, float] | None:
    """
    Resolve per-million-token rates for a model identifier or vendor-prefixed alias.

    :param model: Upstream model identifier or routing name.

    :return: Dictionary with ``input`` and ``output`` USD rates, or ``None`` if unconfigured.
    """
    # Normalize vendor-prefixed identifiers (e.g. "openai/gpt-6-luna") to base cost catalog keys.
    clean_model = model.strip().lower().split("/")[-1]
    costs = MODEL_COSTS.get(clean_model)
    if costs is not None:
        return costs
    for prefix, rates in MODEL_COSTS.items():
        if clean_model.startswith(prefix):
            return rates
    return None


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """
    Estimate execution cost in USD based on input and output token counts.

    :param model: Upstream model identifier or routing name.
    :param tokens_in: Ingress prompt token count.
    :param tokens_out: Egress completion token count.

    :return: Calculated cost in USD rounded to 6 decimal places, or None if the model is unconfigured.
    """
    return estimate_cached_cost(model=model, tokens_in=tokens_in, tokens_out=tokens_out)


def estimate_cached_cost(
    model: str,
    tokens_in: int,
    tokens_out: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float | None:
    """
    Estimate execution cost in USD including Anthropic prompt-cache write and read tokens.

    Applies ``1.25x`` base input rate to ``cache_write_tokens`` and ``0.10x`` base input rate
    to ``cache_read_tokens``.

    :param model: Upstream model identifier or routing name.
    :param tokens_in: Non-cached ingress prompt token count.
    :param tokens_out: Egress completion token count.
    :param cache_write_tokens: Ephemeral cache-creation input token count.
    :param cache_read_tokens: Ephemeral cache-read input token count.

    :return: Calculated cost in USD rounded to 6 decimal places, or None if the model is unconfigured.
    """
    costs = _resolve_model_costs(model)
    if costs is None:
        return None

    cost = (
        tokens_in * costs["input"]
        + tokens_out * costs["output"]
        + cache_write_tokens * costs["input"] * _ANTHROPIC_CACHE_WRITE_MULTIPLIER
        + cache_read_tokens * costs["input"] * _ANTHROPIC_CACHE_READ_MULTIPLIER
    ) / 1_000_000
    return round(cost, 6)
