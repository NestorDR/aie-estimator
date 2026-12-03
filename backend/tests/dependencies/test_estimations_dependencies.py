# tests/dependencies/test_estimations_dependencies.py
"""Unit tests for estimation, cache, session, and caller-tier dependency factories."""

# --- Python Standard Library ---
from collections.abc import Callable
from unittest.mock import MagicMock, patch

# --- Third Party Libraries ---
from fastapi import HTTPException
import pytest

# --- App modules ---
from aie_estimator.dependencies.estimations_dependencies import (
    get_caller_tier,
    get_estimation_service,
    get_exact_cache,
    get_semantic_cache,
    get_session_store,
)
from aie_estimator.domain.estimations_service import EstimationService
from aie_estimator.generation.cag import (
    EstimationExactCache,
    EstimationSemanticCache,
)
from aie_estimator.generation.conversation.store import SessionStore
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.settings import Settings


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "disabled"])
@pytest.mark.parametrize(
    ("factory", "setting_field", "patch_target", "cache_cls"),
    [
        (
            get_exact_cache,
            "enable_exact_cache",
            "aie_estimator.dependencies.estimations_dependencies._get_exact_cache",
            EstimationExactCache,
        ),
        (
            get_semantic_cache,
            "enable_semantic_cache",
            "aie_estimator.dependencies.estimations_dependencies._get_semantic_cache",
            EstimationSemanticCache,
        ),
    ],
    ids=["exact", "semantic"],
)
def test_get_cache_respects_flag(
    factory: Callable[[Settings], object],
    setting_field: str,
    patch_target: str,
    cache_cls: type[object],
    enabled: bool,
) -> None:
    """
    GIVEN settings with exact or semantic cache enabled or disabled
    WHEN the corresponding cache dependency factory is invoked
    THEN it returns the initialized cache when enabled and None without calling the underlying getter when disabled.

    :param factory: Cache dependency factory under test.
    :param setting_field: Boolean Settings field controlling the cache tier.
    :param patch_target: Fully qualified lookup target for the underlying cache factory.
    :param cache_cls: Expected cache class for the mock spec.
    :param enabled: Whether the cache tier flag is active.
    """
    mock_cache = MagicMock(spec=cache_cls)
    settings = Settings(openai_api_key="test-key", **{setting_field: enabled})
    with patch(patch_target, return_value=mock_cache) as mock_getter:
        result = factory(settings)
        if enabled:
            mock_getter.assert_called_once()
            assert result is mock_cache
        else:
            mock_getter.assert_not_called()
            assert result is None


def test_get_semantic_cache_error_returns_none() -> None:
    """
    GIVEN settings with semantic cache enabled but the factory raises an exception
    WHEN get_semantic_cache is invoked
    THEN it catches the exception and returns None gracefully.
    """
    settings = Settings(openai_api_key="test-key", enable_semantic_cache=True)
    with patch(
        "aie_estimator.dependencies.estimations_dependencies._get_semantic_cache",
        side_effect=RuntimeError("Redis connection failed"),
    ):
        result = get_semantic_cache(settings)
        assert result is None


def test_get_estimation_service_wires_collaborators() -> None:
    """
    GIVEN resolved cache and moderation collaborators
    WHEN get_estimation_service is invoked
    THEN it constructs an EstimationService instance with all collaborators assigned.
    """
    mock_exact = MagicMock(spec=EstimationExactCache)
    mock_semantic = MagicMock(spec=EstimationSemanticCache)
    mock_moderation = MagicMock()

    service = get_estimation_service(
        exact_cache=mock_exact,
        semantic_cache=mock_semantic,
        moderation_client=mock_moderation,
    )

    assert isinstance(service, EstimationService)
    assert service.exact_cache is mock_exact
    assert service.semantic_cache is mock_semantic
    assert service.moderation_client is mock_moderation


def test_get_session_store_returns_singleton_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN environment overrides for SESSION_MAX_TURNS and SESSION_TTL_SECONDS
    WHEN get_session_store is invoked multiple times
    THEN the exact same SessionStore singleton instance is returned with matching configuration.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setenv("SESSION_MAX_TURNS", "8")
    monkeypatch.setenv("SESSION_TTL_SECONDS", "1200")

    store_1 = get_session_store()
    store_2 = get_session_store()

    assert isinstance(store_1, SessionStore)
    assert store_1 is store_2
    assert store_1.max_turns == 8
    assert store_1.ttl_seconds == 1200


@pytest.mark.parametrize(
    ("raw_tier", "expected_tier"),
    [
        (None, None),
        ("PM", Tier.PM),
        (" executive ", Tier.EXECUTIVE),
    ],
    ids=["omitted", "uppercase", "padded"],
)
def test_get_caller_tier_valid(
    raw_tier: str | None,
    expected_tier: Tier | None,
) -> None:
    """
    GIVEN valid or omitted X-User-Tier headers
    WHEN get_caller_tier is called
    THEN it returns the normalized Tier or None.

    :param raw_tier: Raw ``X-User-Tier`` header value.
    :param expected_tier: Expected resolved ``Tier`` enum or ``None``.
    """
    tier = get_caller_tier(x_user_tier=raw_tier)

    assert tier is expected_tier


def test_get_caller_tier_rejects_invalid_tier() -> None:
    """
    GIVEN an unknown X-User-Tier header value
    WHEN get_caller_tier is called
    THEN it raises HTTPException with status 400.
    """
    with pytest.raises(HTTPException, match=r"Unknown tier") as exc_info:
        get_caller_tier(x_user_tier="admin")

    assert exc_info.value.status_code == 400
