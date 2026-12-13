# tests/generation/rag/test_idempotency.py
"""Unit tests for RAG estimation idempotency store, SHA-256 conflict detection, and Redis fallback."""

# --- Python Standard Library ---
import json
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
import structlog.testing

# --- App modules ---
from aie_estimator.generation.rag.idempotency import (
    IdempotencyConflictError,
    IdempotencyStore,
    hash_transcript,
)
from aie_estimator.schemas.rag_estimation import Estimate


def _sample_estimate(*, hours: int = 80) -> Estimate:
    """
    Build a deterministic ``Estimate`` fixture for idempotency store tests.

    :param hours: Total estimated hours value.

    :return: Populated ``Estimate`` instance.
    """
    return Estimate(
        total_estimated_hours=hours,
        duration_weeks=2,
        modules=[],
        sources=[],
        assumptions=[],
        confidence="medium",
        reasoning="Grounded in historical budget chunks.",
        insufficient_context_explanation=None,
    )


def test_hash_transcript_normalizes_outer_whitespace() -> None:
    """
    GIVEN identical transcripts differing only in outer whitespace
    WHEN hash_transcript is called
    THEN both produce the same SHA-256 hex digest and omit raw text.
    """
    digest_a = hash_transcript("  Need an OAuth2 portal.  ")
    digest_b = hash_transcript("Need an OAuth2 portal.")
    assert digest_a == digest_b
    assert len(digest_a) == 64
    assert "OAuth2" not in digest_a


@pytest.mark.anyio
async def test_idempotency_store_in_memory_hit_miss_and_ttl_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN an in-memory IdempotencyStore with a short TTL
    WHEN an estimate is stored, fetched before expiry, and fetched after expiry
    THEN it returns the cached Estimate before expiry and None once expired.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    now = 1000.0
    monkeypatch.setattr("aie_estimator.generation.rag.idempotency.time.monotonic", lambda: now)

    store = IdempotencyStore(redis_client=None, ttl_seconds=60)
    digest = hash_transcript("Build fintech portal.")
    estimate = _sample_estimate(hours=120)

    assert await store.get("idem-1", digest) is None

    await store.set("idem-1", digest, estimate)
    assert await store.get("idem-1", digest) == estimate

    now = 1061.0
    assert await store.get("idem-1", digest) is None


@pytest.mark.anyio
async def test_idempotency_store_raises_conflict_on_transcript_mismatch_without_overwriting() -> None:
    """
    GIVEN a cached estimate for key 'idem-2' and transcript A
    WHEN get is called with 'idem-2' and transcript B's digest
    THEN IdempotencyConflictError is raised and the original cached estimate remains intact.
    """
    store = IdempotencyStore(redis_client=None, ttl_seconds=60)
    digest_a = hash_transcript("Project A")
    digest_b = hash_transcript("Project B")
    original = _sample_estimate(hours=100)

    await store.set("idem-2", digest_a, original)

    with (
        structlog.testing.capture_logs() as logs,
        pytest.raises(IdempotencyConflictError, match=r"different transcript"),
    ):
        await store.get("idem-2", digest_b)

    assert any(entry.get("event") == "idempotency_conflict_detected" for entry in logs)
    assert await store.get("idem-2", digest_a) == original


@pytest.mark.anyio
@pytest.mark.parametrize(
    "corrupt_payload",
    [
        "not-valid-json",
        json.dumps(["not", "a", "dict"]),
        json.dumps({"transcript_hash": 123, "estimate": {}}),
        json.dumps({"transcript_hash": hash_transcript("Alpha"), "estimate": {"confidence": "bogus"}}),
    ],
    ids=["invalid_json", "non_dict_json", "non_str_hash", "invalid_estimate_schema"],
)
async def test_idempotency_store_deletes_corrupt_redis_entry_and_returns_none(corrupt_payload: str) -> None:
    """
    GIVEN a Redis entry containing malformed JSON or an invalid Estimate payload
    WHEN get is called
    THEN the corrupt entry is deleted and None is returned as a miss.

    :param corrupt_payload: Malformed cached payload string.
    """
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=corrupt_payload)
    mock_redis.delete = AsyncMock(return_value=1)
    mock_redis.aclose = AsyncMock(return_value=None)

    store = IdempotencyStore(redis_client=mock_redis, ttl_seconds=3600)
    digest = hash_transcript("Alpha")

    with structlog.testing.capture_logs() as logs:
        result = await store.get("corrupt-key", digest)

    assert result is None
    mock_redis.delete.assert_awaited_once_with("idempotency:estimate:corrupt-key")
    assert any(entry.get("event") == "idempotency_deserialization_failed" for entry in logs)
    await store.close()
    mock_redis.aclose.assert_awaited_once()


@pytest.mark.anyio
async def test_idempotency_store_redis_roundtrip_and_fallback_on_redis_error() -> None:
    """
    GIVEN a Redis client that succeeds first and then raises RedisError
    WHEN set, get, delete, and close are called
    THEN Redis payloads omit raw transcripts and RedisError falls back cleanly to in-memory storage.
    """
    mock_redis = MagicMock()
    stored: dict[str, str] = {}

    async def _fake_set(key: str, val: str, ex: int | None = None) -> None:
        """Store serialized idempotency payload in the test dictionary."""
        stored[key] = val

    async def _fake_get(key: str) -> str | None:
        """Retrieve serialized idempotency payload from the test dictionary."""
        return stored.get(key)

    mock_redis.set = AsyncMock(side_effect=_fake_set)
    mock_redis.get = AsyncMock(side_effect=_fake_get)
    mock_redis.delete = AsyncMock(return_value=1)
    mock_redis.aclose = AsyncMock(return_value=None)

    store = IdempotencyStore(redis_client=mock_redis, ttl_seconds=86400)
    transcript = "Confidential client transcript alice@acme.test"
    digest = hash_transcript(transcript)
    estimate = _sample_estimate(hours=90)

    await store.set("redis-key-1", digest, estimate)
    raw_stored = stored["idempotency:estimate:redis-key-1"]
    assert "alice@acme.test" not in raw_stored
    assert digest in raw_stored
    assert await store.get("redis-key-1", digest) == estimate

    # Simulate Redis outage during set, get, delete, and close.
    mock_redis.set = AsyncMock(side_effect=RedisConnectionError("Redis down"))
    mock_redis.get = AsyncMock(side_effect=RedisConnectionError("Redis down"))
    mock_redis.delete = AsyncMock(side_effect=RedisConnectionError("Redis down"))
    mock_redis.aclose = AsyncMock(side_effect=RedisConnectionError("Close failed"))

    with structlog.testing.capture_logs() as logs:
        await store.set("fallback-key", digest, estimate)
        assert await store.get("fallback-key", digest) == estimate
        await store.delete("fallback-key")
        assert await store.get("fallback-key", digest) is None
        await store.close()

    events = [entry.get("event") for entry in logs]
    assert events.count("idempotency_redis_unavailable") == 4
    assert "idempotency_close_failed" in events


def test_idempotency_store_from_host_port_configures_client() -> None:
    """
    GIVEN Redis host, port, and TTL arguments
    WHEN IdempotencyStore.from_host_port is called
    THEN an IdempotencyStore with an initialized async Redis client is returned.
    """
    store = IdempotencyStore.from_host_port(host="redis.local", port=6380, ttl_seconds=1200)
    assert store.redis is not None
    assert store.ttl_seconds == 1200


@pytest.mark.anyio
async def test_idempotency_store_handles_non_ascii_digest_without_type_error() -> None:
    """
    GIVEN a Redis payload carrying a non-ASCII transcript_hash string
    WHEN IdempotencyStore.get compares digests
    THEN IdempotencyConflictError is raised cleanly without TypeError.
    """
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(
        return_value=json.dumps({"transcript_hash": "café-non-ascii-hash", "estimate": {}})
    )
    store = IdempotencyStore(redis_client=mock_redis, ttl_seconds=60)

    with pytest.raises(IdempotencyConflictError, match=r"different transcript"):
        await store.get("non-ascii-digest-key", hash_transcript("Alpha project"))
