# tests/foundation/llm/test_pricing.py

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.foundation.llm.pricing import estimate_cached_cost, estimate_cost


@pytest.mark.parametrize(
    ("model", "tokens_in", "tokens_out", "expected_cost"),
    [
        ("gpt-6-luna", 1_000_000, 1_000_000, 0.60),
        ("openai/gpt-6-luna", 500_000, 200_000, 0.15),
        ("gpt-4o-mini", 0, 0, 0.0),
        ("  GPT-4O-MINI  ", 1_000_000, 1_000_000, 0.75),
        ("claude-haiku-5-5-20261022", 1_000, 1_000, 0.0015),
        ("text-embedding-3-small", 1_000_000, 0, 0.02),
    ],
)
def test_estimate_cost_configured_models(
    model: str,
    tokens_in: int,
    tokens_out: int,
    expected_cost: float,
) -> None:
    """
    GIVEN configured model names and token counts
    WHEN estimate_cost is executed
    THEN it calculates and rounds execution cost in USD accurately.
    """
    assert estimate_cost(model, tokens_in, tokens_out) == expected_cost


@pytest.mark.parametrize(
    "unknown_model",
    [
        "unsupported-model-x",
        "deepseek-ai/DeepSeek-V4-Flash",
        "",
        "unknown/model",
    ],
)
def test_estimate_cost_unconfigured_model_returns_none(unknown_model: str) -> None:
    """
    GIVEN an unconfigured or empty model identifier
    WHEN estimate_cost is executed
    THEN it returns None so callers can treat cost as unknown.
    """
    assert estimate_cost(unknown_model, 1_000, 1_000) is None


@pytest.mark.parametrize(
    ("model", "tokens_in", "tokens_out", "cache_write", "cache_read", "expected_cost"),
    [
        # claude-sonnet-5-5: $2.00/M input, $10.00/M output, $2.50/M write (1.25x), $0.20/M read (0.10x)
        ("claude-sonnet-5-5", 100_000, 10_000, 1_000_000, 500_000, 2.9),
        ("claude-haiku-5-5-20261022", 0, 1_000_000, 1_000_000, 1_000_000, 1.5875),
    ],
)
def test_estimate_cached_cost_configured_models(
    model: str,
    tokens_in: int,
    tokens_out: int,
    cache_write: int,
    cache_read: int,
    expected_cost: float,
) -> None:
    """
    GIVEN a cataloged Anthropic model and standard plus cache-write/read token counts
    WHEN estimate_cached_cost is executed
    THEN it applies 1.25x write and 0.10x read multipliers and rounds to 6 decimal places.
    """
    assert (
        estimate_cached_cost(
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cache_write_tokens=cache_write,
            cache_read_tokens=cache_read,
        )
        == expected_cost
    )


def test_estimate_cached_cost_unconfigured_model_returns_none() -> None:
    """
    GIVEN an unconfigured model identifier
    WHEN estimate_cached_cost is executed
    THEN it returns None.
    """
    assert estimate_cached_cost("unknown-model", 100, 50, 200, 300) is None
