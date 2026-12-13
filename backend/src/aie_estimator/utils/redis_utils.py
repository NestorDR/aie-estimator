# src/aie_estimator/utils/redis_utils.py
"""
Shared async Redis client construction and in-memory TTL (Time-To-Live) cleanup helpers.

Centralizes connection timeout configuration and safe dictionary expiration pruning
for Redis-backed rate limiting and idempotency stores.
"""

# --- Third Party Libraries ---
import redis.asyncio as redis


def create_async_redis_client(
    host: str,
    port: int,
    *,
    socket_timeout: float = 1.0,
) -> redis.Redis:
    """
    Construct an async Redis client with short connection and read timeouts.

    :param host: Redis server hostname or IP address.
    :param port: Redis server TCP port.
    :param socket_timeout: Connection and command timeout in seconds.

    :return: Configured ``redis.asyncio.Redis`` client decoding responses to UTF-8 strings.
    """
    return redis.Redis(
        host=host,
        port=port,
        decode_responses=True,
        socket_timeout=socket_timeout,
        socket_connect_timeout=socket_timeout,
    )


def purge_expired_entries[T](entries: dict[str, tuple[T, float]], now: float) -> None:
    """
    Remove expired ``(value, expires_at)`` entries from an in-memory fallback dictionary.

    Collects expired keys before deleting so dictionary iteration never raises ``RuntimeError``.

    :param entries: Mapping from cache key to ``(payload, monotonic_expires_at)``.
    :param now: Current monotonic clock timestamp in seconds.
    """
    expired_keys = [entry_key for entry_key, (_, expires_at) in entries.items() if expires_at <= now]
    for entry_key in expired_keys:
        entries.pop(entry_key, None)
