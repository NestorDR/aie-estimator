# tests/api/test_rate_limiting.py
"""Unit tests for zero-dependency per-key rate limiting and Redis fallback."""

# --- Python Standard Library ---
from typing import Any
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from fastapi import Request
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
import structlog.testing

# --- App modules ---
from aie_estimator.api.rag.rate_limiting import (
    RateLimiter,
    RateLimitExceededError,
    api_key_identifier,
    rate_limit_exceeded_handler,
)


def _make_request(
    *,
    api_key: str | None = None,
    client_host: str | None = "10.0.0.5",
    path: str = "/api/v1/retrieval/search",
) -> Request:
    """
    Build a minimal Starlette ``Request`` object for rate-limiting unit tests.

    :param api_key: Optional ``X-API-Key`` header value.
    :param client_host: Optional client host string; ``None`` omits client address.
    :param path: Request URL path.

    :return: Configured ``Request`` instance.
    """
    headers = [(b"x-api-key", api_key.encode("utf-8"))] if api_key is not None else []
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": headers,
        "client": (client_host, 12345) if client_host is not None else None,
        "query_string": b"",
    }
    return Request(scope)


def _make_pipeline_redis(counts: dict[str, int]) -> tuple[MagicMock, MagicMock]:
    """
    Build a mocked async Redis client stubbing ``pipeline(transaction=True)`` for rate-limit tests.

    :param counts: Mutable counter map tracking increments per hashed bucket key.

    :return: Tuple of ``(mock_redis, mock_pipeline)``.
    """
    queued_ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    mock_pipe = MagicMock()

    def _incr(key: str) -> MagicMock:
        """Queue a Redis INCR command on the pipeline stub."""
        queued_ops.append(("incr", (key,), {}))
        return mock_pipe

    def _expire(key: str, seconds: int, **kwargs: Any) -> MagicMock:
        """Queue a Redis EXPIRE command on the pipeline stub."""
        queued_ops.append(("expire", (key, seconds), kwargs))
        return mock_pipe

    async def _execute() -> list[Any]:
        """Execute queued pipeline commands sequentially and return command results."""
        results: list[Any] = []
        for op, args, _ in queued_ops:
            if op == "incr":
                bucket = args[0]
                counts[bucket] = counts.get(bucket, 0) + 1
                results.append(counts[bucket])
            elif op == "expire":
                results.append(True)
        queued_ops.clear()
        return results

    mock_pipe.incr = MagicMock(side_effect=_incr)
    mock_pipe.expire = MagicMock(side_effect=_expire)
    mock_pipe.execute = AsyncMock(side_effect=_execute)

    mock_pipe_cm = MagicMock()
    mock_pipe_cm.__aenter__ = AsyncMock(return_value=mock_pipe)
    mock_pipe_cm.__aexit__ = AsyncMock(return_value=False)

    mock_redis = MagicMock()
    mock_redis.pipeline = MagicMock(return_value=mock_pipe_cm)
    mock_redis.aclose = AsyncMock(return_value=None)
    return mock_redis, mock_pipe


def test_api_key_identifier_prefers_header_and_falls_back_to_client_ip() -> None:
    """
    GIVEN requests with X-API-Key, without X-API-Key, and without client info
    WHEN api_key_identifier is called
    THEN it returns the API key first, then client IP, then 'unknown'.
    """
    assert api_key_identifier(_make_request(api_key="key-123", client_host="10.0.0.5")) == "key-123"
    assert api_key_identifier(_make_request(api_key=None, client_host="10.0.0.5")) == "10.0.0.5"
    assert api_key_identifier(_make_request(api_key=None, client_host=None)) == "unknown"


@pytest.mark.anyio
async def test_rate_limiter_enforces_limit_isolates_scopes_and_resets_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN an in-memory RateLimiter with window_seconds=60
    WHEN requests exceed limit in one scope
    THEN RateLimitExceededError is raised, other scopes stay unaffected, and window expiry resets the counter.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    wall_now = 1200.0
    mono_now = 500.0
    monkeypatch.setattr("aie_estimator.api.rag.rate_limiting.time.time", lambda: wall_now)
    monkeypatch.setattr("aie_estimator.api.rag.rate_limiting.time.monotonic", lambda: mono_now)

    limiter = RateLimiter(redis_client=None, window_seconds=60)
    await limiter.check("estimate", "caller-key-1", limit=2)
    await limiter.check("estimate", "caller-key-1", limit=2)

    with pytest.raises(RateLimitExceededError) as exc_info:
        await limiter.check("estimate", "caller-key-1", limit=2)

    assert exc_info.value.limit == 2
    assert exc_info.value.scope == "estimate"
    assert exc_info.value.retry_after_seconds >= 1

    # Separate scope with the same identifier must remain unaffected.
    await limiter.check("retrieval", "caller-key-1", limit=2)

    # Advancing past the 60s window resets the bucket.
    wall_now = 1261.0
    mono_now = 561.0
    await limiter.check("estimate", "caller-key-1", limit=2)


@pytest.mark.anyio
async def test_rate_limiter_redis_counter_and_in_memory_fallback_on_redis_error() -> None:
    """
    GIVEN a RateLimiter backed by Redis pipeline
    WHEN Redis succeeds and then raises RedisError
    THEN Redis keys hash the API key, atomic INCR + EXPIRE(nx=True) runs, and Redis outages fall back without failing open.
    """
    counts: dict[str, int] = {}
    mock_redis, mock_pipe = _make_pipeline_redis(counts)

    limiter = RateLimiter(redis_client=mock_redis, window_seconds=60)
    caller_identifier = "caller-identifier-999"

    await limiter.check("retrieval", caller_identifier, limit=2)
    await limiter.check("retrieval", caller_identifier, limit=2)
    assert len(counts) == 1
    bucket_key = next(iter(counts))
    assert caller_identifier not in bucket_key
    assert bucket_key.startswith("ratelimit:retrieval:")
    mock_pipe.expire.assert_called_with(bucket_key, 60, nx=True)
    assert mock_pipe.execute.await_count == 2

    with pytest.raises(RateLimitExceededError):
        await limiter.check("retrieval", caller_identifier, limit=2)

    # Simulate Redis becoming unreachable: limiter must fall back to in-memory and still block > limit.
    mock_pipe.execute = AsyncMock(side_effect=RedisConnectionError("Redis offline"))
    mock_redis.aclose = AsyncMock(side_effect=RedisConnectionError("Close failed"))

    with structlog.testing.capture_logs() as logs:
        await limiter.check("estimate", caller_identifier, limit=1)
        with pytest.raises(RateLimitExceededError):
            await limiter.check("estimate", caller_identifier, limit=1)
        await limiter.close()

    assert any(entry.get("event") == "rate_limit_redis_unavailable" for entry in logs)
    assert any(entry.get("event") == "rate_limit_close_failed" for entry in logs)
    assert caller_identifier not in str(logs)


@pytest.mark.anyio
async def test_rate_limit_exceeded_handler_returns_429_json_and_retry_after_header() -> None:
    """
    GIVEN a RateLimitExceededError and incoming Request with X-API-Key
    WHEN rate_limit_exceeded_handler handles the exception
    THEN HTTP 429 JSON with detail, limit, retry_after_seconds, and Retry-After header is returned without logging the key.
    """
    req = _make_request(api_key="raw-key-must-not-log", path="/api/v1/estimate/from-transcript")
    err = RateLimitExceededError(limit=10, window_seconds=60, retry_after_seconds=42, scope="estimate")

    with structlog.testing.capture_logs() as logs:
        response = await rate_limit_exceeded_handler(req, err)

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "42"
    assert response.body == b'{"detail":"Rate limit exceeded.","limit":"10/minute","retry_after_seconds":42}'
    assert "raw-key-must-not-log" not in str(logs)
    exceeded = next(entry for entry in logs if entry.get("event") == "rate_limit_exceeded")
    assert exceeded["scope"] == "estimate"
    assert exceeded["limit"] == 10
    assert exceeded["retry_after_seconds"] == 42


def test_rate_limiter_from_host_port_constructs_redis_client() -> None:
    """
    GIVEN Redis host and port settings
    WHEN RateLimiter.from_host_port is called
    THEN a RateLimiter with a configured async Redis client is returned.
    """
    limiter = RateLimiter.from_host_port(host="redis.internal", port=6380, window_seconds=30)
    assert limiter.redis is not None
    assert limiter.window_seconds == 30
