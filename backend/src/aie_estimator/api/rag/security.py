# src/aie_estimator/api/rag/security.py
"""
Constant-time, fail-closed ``X-API-Key`` authentication dependencies for isolated RAG endpoints.

Separates retrieval credentials (``RETRIEVAL_API_KEY``) from generation credentials
(``ESTIMATE_API_KEY``) using FastAPI's ``APIKeyHeader`` security scheme so OpenAPI
documents the ``X-API-Key`` header while missing, empty, or mismatched keys fail closed
with HTTP 401.
"""

# --- Python Standard Library ---
import secrets
from typing import Final

# --- Third Party Libraries ---
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import SecretStr

# --- App modules ---
from aie_estimator.dependencies.common_dependencies import get_settings
from aie_estimator.settings import Settings

_API_KEY_SCHEME: Final[APIKeyHeader] = APIKeyHeader(name="X-API-Key", auto_error=False)


def _verify_api_key(provided: str | None, expected: SecretStr | None) -> None:
    """
    Verify a caller-supplied ``X-API-Key`` header against an expected secret in constant time.

    Fails closed whenever the server secret is unset/blank, the request header is absent,
    or ``secrets.compare_digest`` rejects the value.

    :param provided: Raw ``X-API-Key`` header string extracted by FastAPI, or ``None``.
    :param expected: Configured server ``SecretStr`` credential, or ``None`` if unset.

    :raises HTTPException: HTTP 401 with ``WWW-Authenticate: X-API-Key`` on any auth failure.
    """
    expected_value = expected.get_secret_value() if expected is not None else ""
    # Encode both strings as UTF-8 bytes because secrets.compare_digest rejects non-ASCII str values with TypeError.
    # Constant-time comparison always inspects every byte so attackers cannot guess a key one character at a time by measuring response latency.
    if (
        not expected_value.strip()
        or not provided
        or not secrets.compare_digest(provided.encode("utf-8"), expected_value.encode("utf-8"))
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "X-API-Key"},
        )


async def require_retrieval_key(
    api_key: str | None = Security(_API_KEY_SCHEME),
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Enforce ``RETRIEVAL_API_KEY`` authentication on retrieval endpoints.

    :param api_key: Caller-supplied ``X-API-Key`` header value.
    :param settings: Application settings holding ``retrieval_api_key``.

    :raises HTTPException: HTTP 401 if the key is missing, invalid, or unconfigured.
    """
    _verify_api_key(api_key, settings.retrieval_api_key)


async def require_estimate_key(
    api_key: str | None = Security(_API_KEY_SCHEME),
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Enforce ``ESTIMATE_API_KEY`` authentication on RAG estimation endpoints.

    :param api_key: Caller-supplied ``X-API-Key`` header value.
    :param settings: Application settings holding ``estimate_api_key``.

    :raises HTTPException: HTTP 401 if the key is missing, invalid, or unconfigured.
    """
    _verify_api_key(api_key, settings.estimate_api_key)
