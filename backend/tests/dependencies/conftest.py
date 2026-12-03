# tests/dependencies/conftest.py
"""Shared fixtures for dependency-injection unit test modules."""

# --- Python Standard Library ---
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

# --- Third Party Libraries ---
from fastapi import Request
from psycopg_pool import AsyncConnectionPool
import pytest


@pytest.fixture
def make_request() -> Callable[[AsyncConnectionPool | None], Request]:
    """
    Provide a minimal request-like factory carrying ``app.state.db_pool``.

    :return: Factory callable returning a ``Request``-compatible namespace.
    """
    return lambda db_pool: cast(
        Request,
        SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db_pool=db_pool))),
    )
