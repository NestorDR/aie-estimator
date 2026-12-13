# src/aie_estimator/generation/rag/idempotency.py
"""
Retry-safe idempotency cache with SHA-256 transcript-hash conflict detection.

Stores serialized ``Estimate`` payloads under caller-supplied ``idempotency_key`` entries
for 24 hours in async Redis, falling back transparently to an in-memory TTL (Time-To-Live)
store when Redis is unreachable. Only a SHA-256 digest of the stripped transcript is stored
so raw client transcripts (and PII (Personally Identifiable Information)) never reside in Redis.
"""

# --- Python Standard Library ---
import hashlib
import json
import secrets
import time
from typing import Final

# --- Third Party Libraries ---
from pydantic import ValidationError
import redis.asyncio as redis
from redis.exceptions import RedisError
import structlog

# --- App modules ---
from aie_estimator.schemas.rag_estimation import Estimate
from aie_estimator.utils.constants import SECONDS_PER_DAY
from aie_estimator.utils.redis_utils import create_async_redis_client, purge_expired_entries

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

_KEY_PREFIX: Final[str] = "idempotency:estimate"


class IdempotencyConflictError(Exception):
    """Raised when an existing idempotency key is replayed with a different transcript."""


def hash_transcript(transcript: str) -> str:
    """
    Compute a deterministic SHA-256 hex digest of the stripped client transcript.

    Stripping surrounding whitespace aligns digest comparison with schema-level
    whitespace normalization without persisting any raw transcript text.

    :param transcript: Raw client meeting transcript text.

    :return: Lowercase hexadecimal SHA-256 digest string.
    """
    return hashlib.sha256(transcript.strip().encode("utf-8")).hexdigest()


class IdempotencyStore:
    """Async Redis + in-memory TTL store for retry-safe RAG estimation responses."""

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        ttl_seconds: int = SECONDS_PER_DAY,
    ) -> None:
        """
        Initialize the idempotency store with an optional async Redis client and TTL.

        :param redis_client: Optional ``redis.asyncio.Redis`` client; ``None`` uses in-memory storage only.
        :param ttl_seconds: Retention time-to-live in seconds for cached entries.
        """
        self.redis: Final[redis.Redis | None] = redis_client
        self.ttl_seconds: Final[int] = ttl_seconds
        # Fallback store maps Redis key -> (serialized JSON payload, monotonic expiration timestamp).
        self._memory: dict[str, tuple[str, float]] = {}

    @classmethod
    def from_host_port(
        cls,
        host: str = "localhost",
        port: int = 6379,
        ttl_seconds: int = SECONDS_PER_DAY,
        socket_timeout: float = 1.0,
    ) -> "IdempotencyStore":
        """
        Construct an ``IdempotencyStore`` from Redis host and port with short timeouts.

        :param host: Redis server hostname or IP address.
        :param port: Redis server TCP port.
        :param ttl_seconds: Cache retention TTL in seconds.
        :param socket_timeout: Connection and command timeout in seconds.

        :return: Configured ``IdempotencyStore`` instance.
        """
        client = create_async_redis_client(host=host, port=port, socket_timeout=socket_timeout)
        return cls(redis_client=client, ttl_seconds=ttl_seconds)

    @staticmethod
    def _redis_key(key: str) -> str:
        """
        Build the namespaced Redis key for an idempotency entry.

        :param key: Caller-supplied idempotency key.

        :return: Namespaced Redis key string.
        """
        return f"{_KEY_PREFIX}:{key}"

    def _get_memory(self, redis_key: str) -> str | None:
        """
        Look up a non-expired serialized payload from the in-memory fallback dictionary.

        :param redis_key: Namespaced key to inspect.

        :return: Serialized JSON string if present and unexpired, or ``None``.
        """
        purge_expired_entries(self._memory, time.monotonic())
        entry = self._memory.get(redis_key)
        return entry[0] if entry is not None else None

    def _set_memory(self, redis_key: str, raw_payload: str) -> None:
        """
        Persist a serialized payload in the in-memory fallback dictionary with TTL expiry.

        :param redis_key: Namespaced key to store.
        :param raw_payload: JSON-serialized idempotency envelope string.
        """
        now = time.monotonic()
        purge_expired_entries(self._memory, now)
        self._memory[redis_key] = (raw_payload, now + self.ttl_seconds)

    async def _discard_corrupt_entry(self, key: str, error: Exception) -> None:
        """
        Log a corrupt cached payload warning and delete the entry so the request can recompute.

        :param key: Caller-supplied idempotency key.
        :param error: Parsing or schema validation exception raised while decoding the entry.
        """
        log.warning("idempotency_deserialization_failed", key_prefix=key[:12], error_type=type(error).__name__)
        await self.delete(key)

    async def get(self, key: str, transcript_hash: str) -> Estimate | None:
        """
        Retrieve a cached ``Estimate`` if ``key`` exists and matches ``transcript_hash``.

        Uses constant-time digest comparison so replaying a key with a modified
        transcript raises ``IdempotencyConflictError`` without overwriting the cached entry.
        Corrupt payloads are deleted and treated as cache misses.

        :param key: Caller-supplied idempotency key.
        :param transcript_hash: SHA-256 hex digest of the current request's transcript.

        :return: Cached ``Estimate`` on matching replay, or ``None`` on miss or corruption.
        :raises IdempotencyConflictError: If ``key`` was previously stored for a different transcript.
        """
        redis_key = self._redis_key(key)
        raw: str | bytes | bytearray | None = None
        if self.redis is not None:
            try:
                raw = await self.redis.get(redis_key)
            except RedisError as e:
                log.warning("idempotency_redis_unavailable", operation="get", error_type=type(e).__name__)
                raw = self._get_memory(redis_key)
        else:
            raw = self._get_memory(redis_key)

        if not raw:
            return None

        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Idempotency payload must be a JSON object.")
            stored_hash = payload["transcript_hash"]
            if not isinstance(stored_hash, str):
                raise ValueError("Missing transcript_hash.")
            estimate_data = payload["estimate"]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            await self._discard_corrupt_entry(key, e)
            return None

        # Encode as UTF-8 bytes so non-ASCII corrupted digests never crash secrets.compare_digest with TypeError.
        if not secrets.compare_digest(stored_hash.encode("utf-8"), transcript_hash.encode("utf-8")):
            log.warning("idempotency_conflict_detected", key_prefix=key[:12])
            raise IdempotencyConflictError("Idempotency key was already used with a different transcript.")

        try:
            return Estimate.model_validate(estimate_data)
        except ValidationError as e:
            await self._discard_corrupt_entry(key, e)
            return None

    async def set(self, key: str, transcript_hash: str, estimate: Estimate) -> None:
        """
        Cache an ``Estimate`` alongside its ``transcript_hash`` for ``ttl_seconds``.

        :param key: Caller-supplied idempotency key.
        :param transcript_hash: SHA-256 hex digest of the request transcript.
        :param estimate: Grounded ``Estimate`` instance to persist.
        """
        redis_key = self._redis_key(key)
        raw_payload = json.dumps(
            {
                "transcript_hash": transcript_hash,
                "estimate": estimate.model_dump(mode="json"),
            }
        )
        if self.redis is not None:
            try:
                await self.redis.set(redis_key, raw_payload, ex=self.ttl_seconds)
                return
            except RedisError as e:
                log.warning("idempotency_redis_unavailable", operation="set", error_type=type(e).__name__)
        self._set_memory(redis_key, raw_payload)

    async def delete(self, key: str) -> None:
        """
        Delete an idempotency entry from both in-memory fallback and Redis.

        :param key: Caller-supplied idempotency key to remove.
        """
        redis_key = self._redis_key(key)
        self._memory.pop(redis_key, None)
        if self.redis is not None:
            try:
                await self.redis.delete(redis_key)
            except RedisError as e:
                log.warning("idempotency_redis_unavailable", operation="delete", error_type=type(e).__name__)

    async def close(self) -> None:
        """Close the underlying async Redis client cleanly when configured."""
        if self.redis is None:
            return
        try:
            await self.redis.aclose()
        except RedisError as e:
            log.warning("idempotency_close_failed", error_type=type(e).__name__)
