# src/aie_estimator/api/rag/rate_limiting.py
"""
Zero-dependency per-key fixed-window rate limiting backed by async Redis with in-memory fallback.

Buckets requests by SHA-256 hashed caller identifier (``X-API-Key`` header or client IP)
and route scope (``retrieval`` vs ``estimate``) so raw credentials never appear in Redis
keys or logs (keeping logs free of PII (Personally Identifiable Information)), returning
HTTP 429 JSON with ``Retry-After`` on limit breach.
"""

# --- Python Standard Library ---
import hashlib
import time
from typing import Final

# --- Third Party Libraries ---
from fastapi import Request, status
from fastapi.responses import JSONResponse
import redis.asyncio as redis
from redis.exceptions import RedisError
import structlog

# --- App modules ---
from aie_estimator.utils.redis_utils import create_async_redis_client, purge_expired_entries

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

_KEY_PREFIX: Final[str] = "ratelimit"


class RateLimitExceededError(Exception):
    """Raised when a caller exceeds the configured requests-per-window ceiling for a scope."""

    def __init__(
        self,
        *,
        limit: int,
        window_seconds: int,
        retry_after_seconds: int,
        scope: str,
    ) -> None:
        """
        Store limit metadata needed by the HTTP 429 handler without exposing raw keys.

        :param limit: Maximum allowed requests in one window.
        :param window_seconds: Fixed-window duration in seconds.
        :param retry_after_seconds: Seconds remaining until the current window resets (at least 1).
        :param scope: Isolated route scope (for example, ``"retrieval"`` or ``"estimate"``).
        """
        self.limit: Final[int] = limit
        self.window_seconds: Final[int] = window_seconds
        self.retry_after_seconds: Final[int] = retry_after_seconds
        self.scope: Final[str] = scope
        super().__init__(f"Rate limit exceeded for scope '{scope}'.")


def api_key_identifier(request: Request) -> str:
    """
    Derive the rate-limit caller identifier from ``X-API-Key`` or fallback client IP.

    :param request: Incoming FastAPI ``Request``.

    :return: Raw ``X-API-Key`` value if present, else client host IP or ``"unknown"``.
    """
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return api_key
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Async fixed-window rate limiter using atomic Redis ``INCR`` + ``EXPIRE`` with in-memory fallback."""

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        window_seconds: int = 60,
    ) -> None:
        """
        Initialize the rate limiter with an optional async Redis client and window length.

        :param redis_client: Optional ``redis.asyncio.Redis`` client; ``None`` uses in-memory counters only.
        :param window_seconds: Fixed-window duration in seconds (default 60).
        """
        self.redis: Final[redis.Redis | None] = redis_client
        self.window_seconds: Final[int] = window_seconds
        # Fallback buckets map bucket_key -> (request_count, monotonic_window_expires_at).
        self._memory: dict[str, tuple[int, float]] = {}

    @classmethod
    def from_host_port(
        cls,
        host: str = "localhost",
        port: int = 6379,
        window_seconds: int = 60,
        socket_timeout: float = 1.0,
    ) -> "RateLimiter":
        """
        Construct a ``RateLimiter`` from Redis host and port with short socket timeouts.

        :param host: Redis server hostname or IP address.
        :param port: Redis server TCP port.
        :param window_seconds: Fixed-window duration in seconds.
        :param socket_timeout: Connection and command timeout in seconds.

        :return: Configured ``RateLimiter`` instance.
        """
        client = create_async_redis_client(host=host, port=port, socket_timeout=socket_timeout)
        return cls(redis_client=client, window_seconds=window_seconds)

    @staticmethod
    def _build_bucket_key(scope: str, identifier: str, window_bucket: int) -> str:
        """
        Build a non-PII Redis key by hashing the caller identifier with SHA-256.

        Hashing ensures raw API keys and client IP addresses never appear in Redis keys.

        :param scope: Route scope (for example, ``"retrieval"`` or ``"estimate"``).
        :param identifier: Raw caller identifier (API key or IP address).
        :param window_bucket: Integer fixed-window bucket index.

        :return: Namespaced Redis counter key string.
        """
        id_hash = hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:16]
        return f"{_KEY_PREFIX}:{scope}:{id_hash}:{window_bucket}"

    def _check_memory(self, bucket_key: str, now: float) -> tuple[int, int]:
        """
        Increment an in-memory fixed-window counter and return count and remaining seconds.

        :param bucket_key: Hashed scope-and-window counter key.
        :param now: Current monotonic clock timestamp in seconds.

        :return: Tuple of ``(current_count, retry_after_seconds)``.
        """
        purge_expired_entries(self._memory, now)
        entry = self._memory.get(bucket_key)
        if entry is None or entry[1] <= now:
            count = 1
            expires_at = now + self.window_seconds
        else:
            count = entry[0] + 1
            expires_at = entry[1]
        self._memory[bucket_key] = (count, expires_at)
        retry_after = max(1, int(expires_at - now))
        return count, retry_after

    async def check(self, scope: str, identifier: str, limit: int) -> None:
        """
        Increment the caller's counter for ``scope`` and raise if ``limit`` is exceeded.

        Uses an atomic Redis pipeline (``INCR`` + ``EXPIRE ... NX``) so keys never live
        without a TTL; on ``RedisError``, logs a warning and enforces the same limit via
        process-local in-memory counters so Redis outages never fail open.

        :param scope: Isolated route scope (``"retrieval"`` or ``"estimate"``).
        :param identifier: Caller identifier string (API key or client IP).
        :param limit: Maximum allowed requests per ``window_seconds``.

        :raises RateLimitExceededError: If the caller's request count exceeds ``limit``.
        """
        # Divide Unix seconds into fixed buckets using floor division (`//`): for example, with
        # window_seconds=60, timestamps 1200..1259 fall into bucket 20, which ends at (20 + 1) * 60 = 1260;
        # a caller hitting the limit at t=1242 gets retry_after_seconds = max(1, int(1260 - 1242)) = 18.
        wall_now = time.time()
        window_bucket = int(wall_now // self.window_seconds)
        bucket_key = self._build_bucket_key(scope, identifier, window_bucket)
        window_remaining = max(1, int((window_bucket + 1) * self.window_seconds - wall_now))

        if self.redis is not None:
            try:
                async with self.redis.pipeline(transaction=True) as pipe:
                    pipe.incr(bucket_key)
                    # nx=True sets the TTL only if the key has no expiry yet, preserving the fixed window boundary.
                    pipe.expire(bucket_key, self.window_seconds, nx=True)
                    results = await pipe.execute()
                count = int(results[0])
                if count > limit:
                    raise RateLimitExceededError(
                        limit=limit,
                        window_seconds=self.window_seconds,
                        retry_after_seconds=window_remaining,
                        scope=scope,
                    )
                return
            except RedisError as e:
                log.warning("rate_limit_redis_unavailable", scope=scope, error_type=type(e).__name__)

        count, retry_after = self._check_memory(bucket_key, time.monotonic())
        if count > limit:
            raise RateLimitExceededError(
                limit=limit,
                window_seconds=self.window_seconds,
                retry_after_seconds=retry_after,
                scope=scope,
            )

    async def close(self) -> None:
        """Close the underlying async Redis client cleanly when configured."""
        if self.redis is None:
            return
        try:
            await self.redis.aclose()
        except RedisError as e:
            log.warning("rate_limit_close_failed", error_type=type(e).__name__)


async def rate_limit_exceeded_handler(
    request: Request,
    e: RateLimitExceededError,
) -> JSONResponse:
    """
    Convert ``RateLimitExceededError`` into a structured HTTP 429 response with ``Retry-After``.

    Logs only path, scope, limit, and ``retry_after_seconds``—never the raw API key.

    :param request: Incoming HTTP request that exceeded the rate limit.
    :param e: Raised ``RateLimitExceededError`` exception carrying limit metadata.

    :return: HTTP 429 ``JSONResponse`` with ``Retry-After`` header.
    """
    log.warning(
        "rate_limit_exceeded",
        path=request.url.path,
        scope=e.scope,
        limit=e.limit,
        retry_after_seconds=e.retry_after_seconds,
    )
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "detail": "Rate limit exceeded.",
            "limit": f"{e.limit}/minute",
            "retry_after_seconds": e.retry_after_seconds,
        },
        headers={"Retry-After": str(e.retry_after_seconds)},
    )
