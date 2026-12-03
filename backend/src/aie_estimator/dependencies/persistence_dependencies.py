# src/aie_estimator/dependencies/persistence_dependencies.py
"""PostgreSQL connection pool and repository factories for FastAPI dependency injection.

Resolves the lifespan-owned ``AsyncConnectionPool`` from ``request.app.state`` and binds
stateless repository instances per request so persistence wiring stays decoupled from HTTP
routes and offline test runs without a database fail explicitly with ``ConnectionError``.
"""

# --- Third Party Libraries ---
from fastapi import Depends, Request
from psycopg_pool import AsyncConnectionPool

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.jobs import JobsRepository
from aie_estimator.foundation.persistence.repositories.mappings import MappingsRepository
from aie_estimator.foundation.persistence.repositories.quarantine import QuarantinedRecordsRepository
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository


def get_db_pool(request: Request) -> AsyncConnectionPool:
    """
    Resolve the lifespan-managed PostgreSQL connection pool from application state.

    :param request: Incoming FastAPI HTTP request.

    :return: Active AsyncConnectionPool instance.
    :raises ConnectionError: If PostgreSQL persistence is disabled or unconfigured.
    """
    db_pool: AsyncConnectionPool | None = getattr(request.app.state, "db_pool", None)
    if db_pool is None:
        raise ConnectionError("PostgreSQL connection pool is not initialized.")
    return db_pool


def get_jobs_repository(
    pool: AsyncConnectionPool = Depends(get_db_pool),
) -> JobsRepository:
    """
    Construct a JobsRepository bound to the active PostgreSQL connection pool.

    :param pool: Active AsyncConnectionPool resolved from application state.

    :return: Configured JobsRepository instance.
    """
    return JobsRepository(pool)


def get_mappings_repository(
    pool: AsyncConnectionPool = Depends(get_db_pool),
) -> MappingsRepository:
    """
    Construct a MappingsRepository bound to the active PostgreSQL connection pool.

    :param pool: Active AsyncConnectionPool resolved from application state.

    :return: Configured MappingsRepository instance.
    """
    return MappingsRepository(pool)


def get_quarantined_records_repository(
    pool: AsyncConnectionPool = Depends(get_db_pool),
) -> QuarantinedRecordsRepository:
    """
    Construct a QuarantinedRecordsRepository bound to the active PostgreSQL connection pool.

    :param pool: Active AsyncConnectionPool resolved from application state.

    :return: Configured QuarantinedRecordsRepository instance.
    """
    return QuarantinedRecordsRepository(pool)


def get_vector_store_repository(
    pool: AsyncConnectionPool = Depends(get_db_pool),
) -> VectorStoreRepository:
    """
    Construct a VectorStoreRepository bound to the active PostgreSQL connection pool.

    :param pool: Active AsyncConnectionPool resolved from application state.

    :return: Configured VectorStoreRepository instance.
    """
    return VectorStoreRepository(pool)
