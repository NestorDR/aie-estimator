# tests/api/test_security.py
"""Unit tests for constant-time, fail-closed X-API-Key authentication dependencies."""

# --- Python Standard Library ---
from collections.abc import Awaitable, Callable

# --- Third Party Libraries ---
from fastapi import HTTPException
from pydantic import SecretStr
import pytest

# --- App modules ---
from aie_estimator.api.rag.security import require_estimate_key, require_retrieval_key
from aie_estimator.settings import Environment, Settings


@pytest.mark.anyio
async def test_require_retrieval_and_estimate_keys_accept_matching_secrets() -> None:
    """
    GIVEN distinct configured retrieval_api_key and estimate_api_key secrets
    WHEN each dependency is invoked with its matching X-API-Key value
    THEN both succeed without raising HTTPException.
    """
    settings = Settings(
        app_env=Environment.TEST,
        retrieval_api_key=SecretStr("ret-key-alpha"),
        estimate_api_key=SecretStr("est-key-beta"),
    )

    await require_retrieval_key(api_key="ret-key-alpha", settings=settings)
    await require_estimate_key(api_key="est-key-beta", settings=settings)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("dependency", "provided_key", "retrieval_secret", "estimate_secret"),
    [
        (require_retrieval_key, None, SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_retrieval_key, "", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_retrieval_key, "wrong-key", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_retrieval_key, "café-non-ascii", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_retrieval_key, "est-key-beta", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_retrieval_key, "ret-key-alpha", None, SecretStr("est-key-beta")),
        (require_retrieval_key, "   ", SecretStr("   "), SecretStr("est-key-beta")),
        (require_estimate_key, None, SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_estimate_key, "wrong-key", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_estimate_key, "café-non-ascii", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_estimate_key, "ret-key-alpha", SecretStr("ret-key-alpha"), SecretStr("est-key-beta")),
        (require_estimate_key, "est-key-beta", SecretStr("ret-key-alpha"), None),
    ],
    ids=[
        "retrieval_missing_header",
        "retrieval_empty_header",
        "retrieval_wrong_key",
        "retrieval_non_ascii_key",
        "retrieval_rejects_estimate_key",
        "retrieval_unset_server_key",
        "retrieval_blank_server_key",
        "estimate_missing_header",
        "estimate_wrong_key",
        "estimate_non_ascii_key",
        "estimate_rejects_retrieval_key",
        "estimate_unset_server_key",
    ],
)
async def test_api_key_dependencies_fail_closed_with_401(
    dependency: Callable[[str | None, Settings], Awaitable[None]],
    provided_key: str | None,
    retrieval_secret: SecretStr | None,
    estimate_secret: SecretStr | None,
) -> None:
    """
    GIVEN missing, empty, mismatched, non-ASCII, cross-endpoint, or unset server API keys
    WHEN require_retrieval_key or require_estimate_key is awaited
    THEN HTTPException 401 with WWW-Authenticate: X-API-Key is raised.

    :param dependency: Target authentication dependency coroutine.
    :param provided_key: Caller-supplied header value.
    :param retrieval_secret: Configured retrieval_api_key secret.
    :param estimate_secret: Configured estimate_api_key secret.
    """
    settings = Settings(
        app_env=Environment.TEST,
        retrieval_api_key=retrieval_secret,
        estimate_api_key=estimate_secret,
    )

    with pytest.raises(HTTPException) as exc_info:
        await dependency(provided_key, settings)

    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == {"WWW-Authenticate": "X-API-Key"}
