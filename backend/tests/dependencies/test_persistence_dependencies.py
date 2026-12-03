# tests/dependencies/test_persistence_dependencies.py
"""Unit tests for PostgreSQL pool and repository dependency factories."""

# --- Python Standard Library ---
from collections.abc import Callable
from unittest.mock import MagicMock

# --- Third Party Libraries ---
from fastapi import Request
from psycopg_pool import AsyncConnectionPool
import pytest

# --- App modules ---
from aie_estimator.dependencies.persistence_dependencies import (
    get_db_pool,
    get_jobs_repository,
    get_mappings_repository,
    get_quarantined_records_repository,
    get_vector_store_repository,
)
from aie_estimator.foundation.persistence.repositories.jobs import JobsRepository
from aie_estimator.foundation.persistence.repositories.mappings import MappingsRepository
from aie_estimator.foundation.persistence.repositories.quarantine import QuarantinedRecordsRepository
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository


def test_get_db_pool_returns_pool_or_raises_when_uninitialized(
    make_request: Callable[[AsyncConnectionPool | None], Request],
) -> None:
    """
    GIVEN a FastAPI Request with app.state.db_pool initialized or None
    WHEN get_db_pool is called
    THEN the active pool is returned when present and ConnectionError is raised when uninitialized.

    :param make_request: Request factory fixture.
    """
    with pytest.raises(ConnectionError, match=r"not initialized"):
        get_db_pool(make_request(None))

    mock_pool = MagicMock(spec=AsyncConnectionPool)
    assert get_db_pool(make_request(mock_pool)) is mock_pool


@pytest.mark.parametrize(
    ("factory", "expected_cls"),
    [
        (get_jobs_repository, JobsRepository),
        (get_mappings_repository, MappingsRepository),
        (get_quarantined_records_repository, QuarantinedRecordsRepository),
        (get_vector_store_repository, VectorStoreRepository),
    ],
    ids=["jobs", "mappings", "quarantine", "vector_store"],
)
def test_get_persistence_repositories_wire_pool(
    factory: Callable[..., object],
    expected_cls: type[object],
) -> None:
    """
    GIVEN an active AsyncConnectionPool
    WHEN a repository dependency factory is invoked
    THEN it returns the expected repository class bound to the provided pool.

    :param factory: Repository dependency factory under test.
    :param expected_cls: Expected repository class.
    """
    mock_pool = MagicMock(spec=AsyncConnectionPool)
    repo = factory(pool=mock_pool)

    assert isinstance(repo, expected_cls)
