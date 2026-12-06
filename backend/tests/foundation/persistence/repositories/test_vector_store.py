# tests/foundation/persistence/repositories/test_vector_store.py

"""Unit tests for ``VectorStoreRepository`` using a recording async pool stub."""

# --- Python Standard Library ---
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any

# --- Third Party Libraries ---
from pgvector import HalfVector, Vector
from psycopg.types.json import Jsonb
import pytest
from structlog.testing import capture_logs

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkInsert,
    ChunkMatch,
    DuplicateDocumentError,
    VectorStoreRepository,
)
from aie_estimator.schemas.search import SearchFilters
from aie_estimator.settings import IterativeScanMode


class _RecordingAsyncPool:
    """Minimal async pool/connection/cursor stub recording SQL calls, batch writes, and transaction outcomes."""

    def __init__(
        self,
        *,
        fetchone_results: Sequence[Any] = (),
        fetchall_result: list[Any] | None = None,
        executemany_error: Exception | None = None,
    ) -> None:
        self._fetchone_queue: deque[Any] = deque(fetchone_results)
        self._fetchall_result: list[Any] = [] if fetchall_result is None else fetchall_result
        self._executemany_error = executemany_error
        self.connection_count = 0
        self.rollback_flags: list[bool] = []
        self.executed: list[tuple[Any, Any]] = []
        self.executemany_calls: list[tuple[Any, list[Any]]] = []

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_RecordingAsyncPool]:
        self.connection_count += 1
        yield self

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        try:
            yield
        except BaseException:
            self.rollback_flags.append(True)
            raise
        else:
            self.rollback_flags.append(False)

    @asynccontextmanager
    async def cursor(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[_RecordingAsyncPool]:
        yield self

    async def execute(self, sql: Any, params: Any = None) -> None:
        self.executed.append((sql, params))

    async def executemany(self, sql: Any, params_seq: Sequence[Any]) -> None:
        self.executemany_calls.append((sql, list(params_seq)))
        if self._executemany_error is not None:
            raise self._executemany_error

    async def fetchone(self) -> Any:
        return self._fetchone_queue.popleft()

    async def fetchall(self) -> list[Any]:
        return self._fetchall_result


def _unit_vector(first: float = 1.0) -> list[float]:
    return [first, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]


@pytest.mark.anyio
async def test_find_document_id_returns_match_or_none() -> None:
    """
    GIVEN a recording pool returning a row or None for source_path lookup
    WHEN find_document_id is awaited
    THEN it returns the integer document id when present and None otherwise.
    """
    pool = _RecordingAsyncPool(fetchone_results=[(42,), None])
    repo = VectorStoreRepository(pool)  # type: ignore[arg-type]

    assert await repo.find_document_id("budgets/sample.json") == 42
    assert await repo.find_document_id("budgets/missing.json") is None


@pytest.mark.anyio
async def test_persist_document_with_chunks_wraps_vectors_and_returns_id() -> None:
    """
    GIVEN valid document metadata and chunks with both dense and None embeddings
    WHEN persist_document_with_chunks is awaited
    THEN it inserts the document, batch-inserts chunks with pgvector.Vector and Jsonb, and returns document_id.
    """
    pool = _RecordingAsyncPool(fetchone_results=[(7,)])
    repo = VectorStoreRepository(pool)  # type: ignore[arg-type]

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
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 1
    doc_params = pool.executed[0][1]
    assert doc_params[0] == "budgets/bud-1.json"
    assert doc_params[1] == "historical_budget"
    assert isinstance(doc_params[2], Jsonb)

    assert len(pool.executemany_calls) == 1
    chunk_params = pool.executemany_calls[0][1]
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
    pool = _RecordingAsyncPool(fetchone_results=[(11,)])

    document_id = await VectorStoreRepository(pool).persist_document_with_chunks(  # type: ignore[arg-type]
        source_path="budgets/empty.json",
        document_type="historical_budget",
        doc_metadata={},
        chunks=[],
    )

    assert document_id == 11
    assert pool.rollback_flags == [False]
    assert pool.executemany_calls == []


@pytest.mark.anyio
async def test_persist_document_duplicate_raises_typed_conflict_with_existing_id() -> None:
    """
    GIVEN INSERT ... ON CONFLICT DO NOTHING RETURNING yields None for an existing source_path
    WHEN persist_document_with_chunks is awaited
    THEN it queries the existing document_id in the same transaction and raises DuplicateDocumentError.
    """
    pool = _RecordingAsyncPool(fetchone_results=[None, (99,)])

    with pytest.raises(DuplicateDocumentError, match=r"document_id=99") as exc_info:
        await VectorStoreRepository(pool).persist_document_with_chunks(  # type: ignore[arg-type]
            source_path="budgets/dup.json",
            document_type="historical_budget",
            doc_metadata={},
            chunks=[],
        )

    assert exc_info.value.source_path == "budgets/dup.json"
    assert exc_info.value.document_id == 99
    assert pool.rollback_flags == [True]
    assert pool.executemany_calls == []


@pytest.mark.anyio
async def test_persist_document_duplicate_missing_fallback_raises_runtime_error() -> None:
    """
    GIVEN INSERT ... ON CONFLICT DO NOTHING returns None and the fallback SELECT also returns None
    WHEN persist_document_with_chunks is awaited
    THEN it raises RuntimeError instead of returning a bogus document_id.
    """
    pool = _RecordingAsyncPool(fetchone_results=[None, None])

    with pytest.raises(RuntimeError, match=r"resolve existing document_id"):
        await VectorStoreRepository(pool).persist_document_with_chunks(  # type: ignore[arg-type]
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
    pool = _RecordingAsyncPool(
        fetchone_results=[(15,)],
        executemany_error=RuntimeError("chunk write failed"),
    )

    chunks = [ChunkInsert(chunk_type="budget_component", content="x", embedding=_unit_vector())]
    with pytest.raises(RuntimeError, match=r"chunk write failed"):
        await VectorStoreRepository(pool).persist_document_with_chunks(  # type: ignore[arg-type]
            source_path="budgets/fail.json",
            document_type="historical_budget",
            doc_metadata={},
            chunks=chunks,
        )

    assert pool.rollback_flags == [True]


@pytest.mark.anyio
async def test_search_by_cosine_distance_binds_halfvec_and_returns_matches() -> None:
    """
    GIVEN a 1536-dimensional query vector, k >= 1, and no active filters
    WHEN search_by_cosine_distance is awaited
    THEN it queries chunks INNER JOIN documents without SET LOCAL and returns ChunkMatch rows.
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
    pool = _RecordingAsyncPool(fetchall_result=expected)

    with capture_logs() as logs:
        matches = await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
            _unit_vector(),
            k=3,
            filters=SearchFilters(),
        )

    assert matches == expected
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 1
    sql_query, params = pool.executed[0]
    sql_text = sql_query.as_string(None)
    assert 'INNER JOIN "public"."documents" d ON d.id = c.document_id' in sql_text
    assert "(c.embedding::halfvec(1536)) <=> %s" in sql_text
    assert "ORDER BY (c.embedding::halfvec(1536)) <=> %s ASC" in sql_text
    assert isinstance(params[0], HalfVector)
    assert isinstance(params[1], HalfVector)
    assert params[2] == 3
    search_logs = [entry for entry in logs if entry["event"] == "vector_chunks_searched"]
    assert len(search_logs) == 1
    assert search_logs[0]["has_filters"] is False
    assert search_logs[0]["filter_count"] == 0
    assert search_logs[0]["iterative_scan"] == "off"


@pytest.mark.anyio
async def test_search_by_cosine_distance_applies_all_filter_predicates_and_pii_safe_logs() -> None:
    """
    GIVEN SearchFilters exercising column equality, document JSONB @>, and year range bounds
    WHEN search_by_cosine_distance is awaited with iterative_scan='strict_order'
    THEN SET LOCAL runs in a transaction, jsonb_typeof guards year once, params bind in order, and logs omit values.
    """
    filters = SearchFilters(
        document_type="historical_budget",
        chunk_type="budget_component",
        client_sector="finance",
        main_technology="Python",
        year_min=2022,
        year_max=2025,
    )
    pool = _RecordingAsyncPool(fetchall_result=[])

    with capture_logs() as logs:
        matches = await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
            _unit_vector(),
            k=5,
            filters=filters,
            iterative_scan="strict_order",
        )

    assert matches == []
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 2

    set_local_sql = pool.executed[0][0].as_string(None)
    assert set_local_sql == "SET LOCAL hnsw.iterative_scan = 'strict_order';"

    search_sql, params = pool.executed[1]
    sql_text = search_sql.as_string(None)
    assert "c.chunk_type = %s" in sql_text
    assert "d.document_type = %s" in sql_text
    assert "d.metadata @> %s" in sql_text
    assert "c.metadata @>" not in sql_text
    assert sql_text.count("jsonb_typeof(d.metadata -> 'year') = 'number'") == 1
    assert "(d.metadata ->> 'year')::integer >= %s" in sql_text
    assert "(d.metadata ->> 'year')::integer <= %s" in sql_text

    assert isinstance(params[0], HalfVector)
    assert params[1] == "budget_component"
    assert params[2] == "historical_budget"
    assert isinstance(params[3], Jsonb)
    assert params[3].obj == {
        "client_sector": "finance",
        "main_technology": "Python",
    }
    assert params[4:6] == (2022, 2025)
    assert isinstance(params[6], HalfVector)
    assert params[7] == 5

    search_logs = [entry for entry in logs if entry["event"] == "vector_chunks_searched"]
    assert len(search_logs) == 1
    assert search_logs[0]["has_filters"] is True
    assert search_logs[0]["filter_count"] == 6
    assert search_logs[0]["iterative_scan"] == "strict_order"
    serialized_logs = str(logs)
    for secret_value in ("finance", "Python"):
        assert secret_value not in serialized_logs


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("iterative_scan", "expected_set_local"),
    [
        ("strict_order", "SET LOCAL hnsw.iterative_scan = 'strict_order';"),
        ("relaxed_order", "SET LOCAL hnsw.iterative_scan = 'relaxed_order';"),
        ("off", None),
    ],
    ids=["strict-order", "relaxed-order", "off"],
)
async def test_search_by_cosine_distance_iterative_scan_modes(
    iterative_scan: IterativeScanMode,
    expected_set_local: str | None,
) -> None:
    """
    GIVEN an active filter and a configured iterative_scan mode
    WHEN search_by_cosine_distance is awaited
    THEN SET LOCAL runs inside the transaction for strict_order/relaxed_order and is skipped for off.

    :param iterative_scan: Configured HNSW iterative scan mode.
    :param expected_set_local: Expected SET LOCAL statement, or None when skipped.
    """
    pool = _RecordingAsyncPool(fetchall_result=[])

    await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
        _unit_vector(),
        k=5,
        filters=SearchFilters(year_min=2024, year_max=2024),
        iterative_scan=iterative_scan,
    )

    assert pool.rollback_flags == [False]
    if expected_set_local is None:
        assert len(pool.executed) == 1
    else:
        assert len(pool.executed) == 2
        assert pool.executed[0][0].as_string(None) == expected_set_local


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
        (
            lambda repo: repo.search_by_cosine_distance([0.1] * 1536, k=5, iterative_scan="bogus"),  # type: ignore[arg-type]
            r"Unsupported iterative_scan mode",
        ),
    ],
    ids=[
        "find_blank_path",
        "persist_blank_path",
        "persist_blank_type",
        "search_bad_k",
        "search_empty_vec",
        "search_bad_dims",
        "search_bad_iterative_scan",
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
    pool = _RecordingAsyncPool()
    repo = VectorStoreRepository(pool)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=error_pattern):
        await invoke(repo)

    assert pool.connection_count == 0
