# src/aie_estimator/foundation/persistence/database.py

"""
Asynchronous PostgreSQL connection pool lifecycle with ``pgvector`` codec registration.

Keeps schema migrations outside application startup (via the explicit CLI) while ensuring every
pooled connection registers ``vector`` codecs before repositories execute queries.
"""

# --- Python Standard Library ---
from typing import Final

# --- Third Party Libraries ---
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool
import structlog

# --- App modules ---
from aie_estimator.settings import Settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

DEFAULT_MIN_POOL_SIZE: Final[int] = 1
DEFAULT_MAX_POOL_SIZE: Final[int] = 10
DEFAULT_POOL_TIMEOUT_SECONDS: Final[float] = 10.0


async def open_pool(settings: Settings) -> AsyncConnectionPool:
    """
    Create and open the asynchronous PostgreSQL connection pool, verifying connectivity.

    :param settings: Application settings containing single-source PostgreSQL configuration.

    :return: Opened AsyncConnectionPool instance.
    :raises ConnectionError: If PostgreSQL is unconfigured or the pool fails to open.
    """
    conn_kwargs = settings.get_database_kwargs()
    if conn_kwargs is None:
        raise ConnectionError("PostgreSQL is not configured.")

    pool = AsyncConnectionPool(
        kwargs=conn_kwargs,
        min_size=DEFAULT_MIN_POOL_SIZE,
        max_size=DEFAULT_MAX_POOL_SIZE,
        timeout=DEFAULT_POOL_TIMEOUT_SECONDS,
        # Requires migration 0003 (`CREATE EXTENSION vector`) before startup; missing codecs fail pool.open() on timeout.
        configure=register_vector_async,
        open=False,
    )
    try:
        # Pass DEFAULT_POOL_TIMEOUT_SECONDS explicitly so pool.open() does not stall for psycopg_pool's 30s default.
        await pool.open(wait=True, timeout=DEFAULT_POOL_TIMEOUT_SECONDS)
    except Exception as e:
        await pool.close()
        log.critical("database_pool_failed", error=repr(e), exc_info=e)
        raise ConnectionError(f"Failed to open PostgreSQL connection pool: {e!r}") from e

    log.info("database_pool_initialized", min_size=DEFAULT_MIN_POOL_SIZE, max_size=DEFAULT_MAX_POOL_SIZE)
    return pool


async def close_pool(pool: AsyncConnectionPool | None) -> None:
    """
    Close the asynchronous PostgreSQL connection pool cleanly if initialized.

    :param pool: Active AsyncConnectionPool instance or None when unconfigured.
    """
    if pool is None:
        return
    await pool.close()
    log.info("database_pool_closed")
