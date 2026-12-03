# tests/dependencies/test_common_dependencies.py
"""Unit tests for shared external LLM client dependency factories."""

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
import pytest

# --- App modules ---
from aie_estimator.dependencies.common_dependencies import get_anthropic_client


@pytest.mark.parametrize("api_key", ["", "sk-ant-test-key"], ids=["missing-key", "configured-key"])
def test_get_anthropic_client_respects_api_key(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str,
) -> None:
    """
    GIVEN ANTHROPIC_API_KEY is unset or configured
    WHEN get_anthropic_client is invoked
    THEN it returns None when empty and an AsyncAnthropic client when configured.

    :param monkeypatch: Pytest monkeypatch fixture.
    :param api_key: Environment value for ``ANTHROPIC_API_KEY``.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", api_key)

    client = get_anthropic_client()

    if api_key:
        assert isinstance(client, AsyncAnthropic)
    else:
        assert client is None
