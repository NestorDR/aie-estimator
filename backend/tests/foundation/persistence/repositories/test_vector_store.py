# tests/foundation/persistence/repositories/test_vector_store.py

"""Unit tests for ``VectorStoreRepository`` using mocked async pools and cursors."""

# --- Python Standard Library ---
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from pgvector import HalfVector, Vector
from psycopg.types.json import Jsonb
import pytest

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkInsert,
    ChunkMatch,
    DuplicateDocumentError,
    VectorStoreRepository,
)


def _make_mock_pool(cursor: MagicMock) -> tuple[MagicMock, list[bool]]:
    """Build an async pool mock that records whether any transaction exited with an exception."""
    conn = MagicMock()
    rollback_flags: list[bool] = []

    @asynccontextmanager
    async def _cursor(*args: Any, **kwargs: Any):
        yield cursor

    @asynccontextmanager
    async def _tx():
        try:
            yield
        except BaseException:
            rollback_flags.append(True)
            raise
        else:
            rollback_flags.append(False)

    @asynccontextmanager
    async def _connection():
        yield conn

    conn.cursor = _cursor
    conn.transaction = _tx
    pool = MagicMock()
    pool.connection = _connection
    return pool, rollback_flags


def _unit_vector(first: float = 1.0) -> list[float]:
    return [first, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]


@pytest.mark.anyio
async def test_find_document_id_returns_match_or_none() -> None:
    """
    GIVEN a mocked pool returning a row or None for source_path lookup
    WHEN find_document_id is awaited
    THEN it returns the integer document id when present and None otherwise.
    """
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(side_effect=[(42,), None])
    pool, _ = _make_mock_pool(cursor)
    repo = VectorStoreRepository(pool)

    assert await repo.find_document_id("budgets/sample.json") == 42
    assert await repo.find_document_id("budgets/missing.json") is None


@pytest.mark.anyio
async def test_persist_document_with_chunks_wraps_vectors_and_returns_id() -> None:
    """
    GIVEN valid document metadata and chunks with both dense and None embeddings
    WHEN persist_document_with_chunks is awaited
    THEN it inserts the document, batch-inserts chunks with pgvector.Vector and Jsonb, and returns document_id.
    """
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=(7,))
    cursor.executemany = AsyncMock()
    pool, rollback_flags = _make_mock_pool(cursor)
    repo = VectorStoreRepository(pool)

    chunks = [
        ChunkInsert(
            chunk_type="budget_component",
            content="Auth component",
            embedding=_unit_vector(),
            metadata={"chunk_id": "BUD-1::C1", "token_count": 12},
        ),
        ChunkInsert(
            chunk_type="budget_parent",
            content="Full budget",
            embedding=None,
            metadata={"chunk_id": "BUD-1::parent", "token_count": 40},
        ),
    ]

    document_id = await repo.persist_document_with_chunks(
        source_path="budgets/bud-1.json",
        document_type="historical_budget",
        doc_metadata={"budget_id": "BUD-1"},
        chunks=chunks,
    )

    assert document_id == 7
    assert rollback_flags == [False]
    cursor.execute.assert_awaited_once()
    doc_params = cursor.execute.await_args.args[1]
    assert doc_params[0] == "budgets/bud-1.json"
    assert doc_params[1] == "historical_budget"
    assert isinstance(doc_params[2], Jsonb)

    cursor.executemany.assert_awaited_once()
    chunk_params = cursor.executemany.await_args.args[1]
    assert len(chunk_params) == 2
    assert chunk_params[0][0] == 7
    assert chunk_params[0][1] == "budget_component"
    assert isinstance(chunk_params[0][3], Vector)
    assert isinstance(chunk_params[0][4], Jsonb)
    assert chunk_params[1][3] is None


@pytest.mark.anyio
async def test_persist_document_with_empty_chunks_skips_executemany() -> None:
    """
    GIVEN an empty sequence of ChunkInsert
    WHEN persist_document_with_chunks is awaited
    THEN it inserts the document row without invoking executemany.
    """
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=(11,))
    cursor.executemany = AsyncMock()
    pool, rollback_flags = _make_mock_pool(cursor)

    document_id = await VectorStoreRepository(pool).persist_document_with_chunks(
        source_path="budgets/empty.json",
        document_type="historical_budget",
        doc_metadata={},
        chunks=[],
    )

    assert document_id == 11
    assert rollback_flags == [False]
    cursor.executemany.assert_not_called()


@pytest.mark.anyio
async def test_persist_document_duplicate_raises_typed_conflict_with_existing_id() -> None:
    """
    GIVEN INSERT ... ON CONFLICT DO NOTHING RETURNING yields None for an existing source_path
    WHEN persist_document_with_chunks is awaited
    THEN it queries the existing document_id in the same transaction and raises DuplicateDocumentError.
    """
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(side_effect=[None, (99,)])
    cursor.executemany = AsyncMock()
    pool, rollback_flags = _make_mock_pool(cursor)

    with pytest.raises(DuplicateDocumentError, match=r"document_id=99") as exc_info:
        await VectorStoreRepository(pool).persist_document_with_chunks(
            source_path="budgets/dup.json",
            document_type="historical_budget",
            doc_metadata={},
            chunks=[],
        )

    assert exc_info.value.source_path == "budgets/dup.json"
    assert exc_info.value.document_id == 99
    assert rollback_flags == [True]
    cursor.executemany.assert_not_called()


@pytest.mark.anyio
async def test_persist_document_duplicate_missing_fallback_raises_runtime_error() -> None:
    """
    GIVEN INSERT ... ON CONFLICT DO NOTHING returns None and the fallback SELECT also returns None
    WHEN persist_document_with_chunks is awaited
    THEN it raises RuntimeError instead of returning a bogus document_id.
    """
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(side_effect=[None, None])
    pool, _ = _make_mock_pool(cursor)

    with pytest.raises(RuntimeError, match=r"resolve existing document_id"):
        await VectorStoreRepository(pool).persist_document_with_chunks(
            source_path="budgets/race.json",
            document_type="historical_budget",
            doc_metadata={},
            chunks=[],
        )


@pytest.mark.anyio
async def test_persist_document_rolls_back_transaction_when_chunk_insert_fails() -> None:
    """
    GIVEN a chunk batch insert that raises an error after document insertion
    WHEN persist_document_with_chunks is awaited
    THEN the transaction exits with an exception so PostgreSQL rolls back the document row.
    """
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=(15,))
    cursor.executemany = AsyncMock(side_effect=RuntimeError("chunk write failed"))
    pool, rollback_flags = _make_mock_pool(cursor)

    chunks = [ChunkInsert(chunk_type="budget_component", content="x", embedding=_unit_vector())]
    with pytest.raises(RuntimeError, match=r"chunk write failed"):
        await VectorStoreRepository(pool).persist_document_with_chunks(
            source_path="budgets/fail.json",
            document_type="historical_budget",
            doc_metadata={},
            chunks=chunks,
        )

    assert rollback_flags == [True]


@pytest.mark.anyio
async def test_search_by_cosine_distance_binds_halfvec_and_returns_matches() -> None:
    """
    GIVEN a 1536-dimensional query vector and k >= 1
    WHEN search_by_cosine_distance is awaited
    THEN it binds pgvector.HalfVector parameters against (embedding::halfvec(1536)) <=> %s and returns ChunkMatch rows.
    """
    expected = [
        ChunkMatch(
            id=1,
            document_id=7,
            chunk_type="budget_component",
            content="OAuth gateway",
            metadata={"budget_id": "BUD-1"},
            distance=0.12,
        )
    ]
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchall = AsyncMock(return_value=expected)
    pool, _ = _make_mock_pool(cursor)

    matches = await VectorStoreRepository(pool).search_by_cosine_distance(_unit_vector(), k=3)

    assert matches == expected
    cursor.execute.assert_awaited_once()
    sql_query, params = cursor.execute.await_args.args
    sql_text = sql_query.as_string(None)
    assert "(embedding::halfvec(1536)) <=> %s" in sql_text
    assert "ORDER BY (embedding::halfvec(1536)) <=> %s ASC" in sql_text
    assert isinstance(params[0], HalfVector)
    assert isinstance(params[1], HalfVector)
    assert params[2] == 3


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("invoke", "error_pattern"),
    [
        (lambda repo: repo.find_document_id("   "), r"source_path cannot be empty"),
        (
            lambda repo: repo.persist_document_with_chunks(
                source_path=" ",
                document_type="historical_budget",
                doc_metadata={},
                chunks=[],
            ),
            r"source_path cannot be empty",
        ),
        (
            lambda repo: repo.persist_document_with_chunks(
                source_path="a.json",
                document_type="  ",
                doc_metadata={},
                chunks=[],
            ),
            r"document_type cannot be empty",
        ),
        (lambda repo: repo.search_by_cosine_distance([0.1] * 1536, k=0), r"k must be >= 1"),
        (lambda repo: repo.search_by_cosine_distance([], k=5), r"1536 dimensions"),
        (lambda repo: repo.search_by_cosine_distance([0.1] * 3, k=5), r"1536 dimensions"),
    ],
    ids=[
        "find_blank_path",
        "persist_blank_path",
        "persist_blank_type",
        "search_bad_k",
        "search_empty_vec",
        "search_bad_dims",
    ],
)
async def test_vector_store_validation_guards_fail_before_pool_access(
    invoke: Callable[[VectorStoreRepository], Awaitable[Any]],
    error_pattern: str,
) -> None:
    """
    GIVEN invalid repository arguments (blank strings, k < 1, or wrong vector dimensions)
    WHEN repository methods are called
    THEN ValueError is raised before acquiring a database connection.
    """
    pool = MagicMock()
    repo = VectorStoreRepository(pool)

    with pytest.raises(ValueError, match=error_pattern):
        await invoke(repo)

    pool.connection.assert_not_called()
