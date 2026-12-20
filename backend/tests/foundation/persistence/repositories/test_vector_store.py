# tests/foundation/persistence/repositories/test_vector_store.py

"""Unit tests for ``VectorStoreRepository`` using a recording async pool stub."""

# --- Python Standard Library ---
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date
import logging
from typing import Any

# --- Third Party Libraries ---
from pgvector import HalfVector, Vector
from psycopg.rows import dict_row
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
        fetchone_results: list[Any] | None = None,
        fetchall_result: list[Any] | None = None,
        executemany_error: Exception | None = None,
    ) -> None:
        self._fetchone_queue: deque[Any] = deque([] if fetchone_results is None else fetchone_results)
        self._fetchall_result: list[Any] = [] if fetchall_result is None else fetchall_result
        self._executemany_error = executemany_error
        self.connection_count = 0
        self.rollback_flags: list[bool] = []
        self.executed: list[tuple[Any, Any]] = []
        self.executemany_calls: list[tuple[Any, list[Any]]] = []
        self.cursor_row_factories: list[Any] = []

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
    async def cursor(self, *_args: Any, **kwargs: Any) -> AsyncIterator[_RecordingAsyncPool]:
        self.cursor_row_factories.append(kwargs.get("row_factory"))
        yield self

    async def execute(self, sql: Any, params: Any = None) -> None:
        self.executed.append((sql, params))

    async def executemany(self, sql: Any, params_seq: list[Any]) -> None:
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
    THEN it sets transaction-local HNSW GUCs via parameterized set_config, queries chunks INNER JOIN documents, and returns ChunkMatch rows.
    """
    expected = [
        ChunkMatch(
            id=1,
            document_id=7,
            source_path="budgets/bud-1.json",
                document_type="historical_budget",
            document_metadata={"budget_id": "BUD-1", "country": "ES"},
            chunk_type="budget_component",
            content="OAuth gateway",
            metadata={"budget_id": "BUD-1"},
            distance=0.12,
        )
    ]
    pool = _RecordingAsyncPool(fetchall_result=expected)

    with capture_logs() as logs:
        matches, filtered_candidates = await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
            _unit_vector(),
            k=3,
            filters=SearchFilters(),
        )

    assert matches == expected
    assert filtered_candidates is None
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 2
    assert pool.cursor_row_factories[-1] is not dict_row
    guc_sql, guc_params = pool.executed[0]
    assert "set_config('hnsw.ef_search', %(ef_search)s, true)" in guc_sql.as_string(None)
    assert "set_config('hnsw.iterative_scan', %(iterative_scan)s, true)" in guc_sql.as_string(None)
    assert guc_params == {"ef_search": "40", "iterative_scan": "off"}

    sql_query, params = pool.executed[1]
    sql_text = sql_query.as_string(None)
    assert "filtered_count_cte" not in sql_text
    assert "d.source_path, d.document_type, d.metadata AS document_metadata" in sql_text
    assert 'INNER JOIN "public"."documents" d ON d.id = c.document_id' in sql_text
    assert "(c.embedding::halfvec(1536)) <=> %(query_halfvec)s" in sql_text
    assert "ORDER BY (c.embedding::halfvec(1536)) <=> %(query_halfvec)s ASC LIMIT %(k)s" in sql_text
    assert isinstance(params, dict)
    assert set(params.keys()) == {"query_halfvec", "k"}
    assert isinstance(params["query_halfvec"], HalfVector)
    assert params["k"] == 3
    search_logs = [entry for entry in logs if entry["event"] == "vector_chunks_searched"]
    assert len(search_logs) == 1
    assert search_logs[0]["mode"] == "vector"
    assert search_logs[0]["filtered_candidates"] is None
    assert search_logs[0]["empty_reason"] is None
    assert search_logs[0]["distance_threshold"] is None
    assert search_logs[0]["has_filters"] is False
    assert search_logs[0]["filter_count"] == 0
    assert search_logs[0]["iterative_scan"] == "off"
    assert search_logs[0]["ef_search"] == 40


@pytest.mark.anyio
async def test_search_by_cosine_distance_applies_all_filter_predicates_and_pii_safe_logs() -> None:
    """
    GIVEN SearchFilters exercising column equality, tech_stack JSONB overlap, and cross-family year bounds
    WHEN search_by_cosine_distance is awaited with iterative_scan='strict_order'
    THEN set_config runs in a transaction, filtered_count_cte returns cardinality in one query, and logs omit values.
    """
    filters = SearchFilters(
        document_types=["historical_budget"],
        chunk_types=["budget_component", "budget_segment"],
        client_sectors=["finance", "healthcare"],
        complexity="high",
        country="ES",
        main_technology="Python",
        tech_stack=["python", "postgresql"],
        year_min=2022,
        year_max=2025,
    )
    pool = _RecordingAsyncPool(
        fetchall_result=[
            {
                "filtered_candidates": 4,
                "id": 10,
                "document_id": 2,
                "source_path": "budgets/bud-2.json",
                "document_type": "historical_budget",
                "document_metadata": {"year": 2024},
                "chunk_type": "budget_component",
                "content": "FastAPI service",
                "metadata": {"tech_stack": ["python"]},
                "distance": 0.18,
            }
        ]
    )

    with capture_logs() as logs:
        matches, filtered_candidates = await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
            _unit_vector(),
            k=5,
            filters=filters,
            distance_threshold=0.6,
            iterative_scan="strict_order",
        )

    assert len(matches) == 1
    assert matches[0].id == 10
    assert filtered_candidates == 4
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 2
    assert pool.cursor_row_factories[-1] is dict_row

    set_config_sql, set_config_params = pool.executed[0]
    assert "set_config('hnsw.ef_search'" in set_config_sql.as_string(None)
    assert "set_config('hnsw.iterative_scan'" in set_config_sql.as_string(None)
    assert set_config_params == {"ef_search": "40", "iterative_scan": "strict_order"}

    search_sql, params = pool.executed[1]
    sql_text = search_sql.as_string(None)
    for snippet in (
        "filtered_count_cte AS (",
        "LEFT JOIN hits_cte h ON TRUE",
        "c.chunk_type = ANY(%(chunk_types)s)",
        "d.document_type = ANY(%(document_types)s)",
        "(d.metadata ->> 'client_sector') = ANY(%(client_sectors)s)",
        "d.metadata @> %(doc_contains)s",
        "c.metadata @> %(chunk_contains)s",
        "jsonb_typeof(c.metadata -> 'tech_stack') = 'array'",
        "(c.metadata -> 'tech_stack') ?| %(tech_stack)s::text[]",
        "d.document_type = 'historical_budget'",
        "(d.metadata ->> 'year')::integer >= %(year_min)s",
        "(d.metadata ->> 'year')::integer <= %(year_max)s",
        "d.document_type = 'meeting_transcript'",
        "(d.metadata ->> 'meeting_date') ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'",
        "(d.metadata ->> 'meeting_date')::date >= %(year_min_date)s",
        "(d.metadata ->> 'meeting_date')::date <= %(year_max_date)s",
        "d.document_type = 'technical_doc'",
        "(c.embedding::halfvec(1536)) <=> %(query_halfvec)s <= %(distance_threshold)s",
    ):
        assert snippet in sql_text
    assert sql_text.count("jsonb_typeof(d.metadata -> 'year') = 'number'") == 2

    assert isinstance(params, dict)
    assert isinstance(params["query_halfvec"], HalfVector)
    assert params["chunk_types"] == ["budget_component", "budget_segment"]
    assert params["document_types"] == ["historical_budget"]
    assert params["client_sectors"] == ["finance", "healthcare"]
    assert params["doc_contains"].obj == {"main_technology": "Python", "country": "ES"}
    assert params["chunk_contains"].obj == {"complexity": "high"}
    assert params["tech_stack"] == ["python", "postgresql"]
    assert params["year_min"] == 2022 and params["year_max"] == 2025
    assert params["year_min_date"] == date(2022, 1, 1) and params["year_max_date"] == date(2025, 12, 31)
    assert params["distance_threshold"] == pytest.approx(0.6) and params["k"] == 5

    search_logs = [entry for entry in logs if entry["event"] == "vector_chunks_searched"]
    assert len(search_logs) == 1
    assert search_logs[0]["mode"] == "vector"
    assert search_logs[0]["filtered_candidates"] == 4
    assert search_logs[0]["empty_reason"] is None
    assert search_logs[0]["has_filters"] is True and search_logs[0]["filter_count"] == 9
    assert search_logs[0]["iterative_scan"] == "strict_order" and search_logs[0]["ef_search"] == 40
    serialized_logs = str(logs)
    for secret_value in ("finance", "healthcare", "Python", "postgresql", "high", "ES"):
        assert secret_value not in serialized_logs


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filtered_count", "expected_reason", "expected_level"),
    [
        (0, "filters_matched_zero", "warning"),
        (7, "threshold_excluded_all", "info"),
    ],
    ids=["filters-matched-zero-warning", "threshold-excluded-all-info"],
)
async def test_filtered_empty_search_emits_cardinality_and_empty_reason_log(
    caplog: pytest.LogCaptureFixture,
    filtered_count: int,
    expected_reason: str,
    expected_level: str,
) -> None:
    """
    GIVEN a filtered search where LEFT JOIN hits_cte yields 1 row with id=None
    WHEN search_by_cosine_distance completes with zero matches
    THEN matches is empty, filtered_candidates reflects pre-threshold count, and empty_reason logs at expected severity.

    :param caplog: Pytest log capture fixture (verifying structlog bound call level).
    :param filtered_count: Pre-threshold candidate count emitted by filtered_count_cte.
    :param expected_reason: Expected ``empty_reason`` token.
    :param expected_level: Expected structlog log level.
    """
    pool = _RecordingAsyncPool(fetchall_result=[{"filtered_candidates": filtered_count, "id": None}])

    with caplog.at_level(logging.INFO), capture_logs() as logs:
        matches, filtered_candidates = await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
            _unit_vector(),
            k=5,
            filters=SearchFilters(tech_stack=["rust"]),
            distance_threshold=0.2,
        )

    assert matches == []
    assert filtered_candidates == filtered_count
    search_logs = [entry for entry in logs if entry["event"] == "vector_chunks_searched"]
    assert len(search_logs) == 1
    assert search_logs[0]["log_level"] == expected_level
    assert search_logs[0]["filtered_candidates"] == filtered_count
    assert search_logs[0]["empty_reason"] == expected_reason
    assert "rust" not in str(logs)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("iterative_scan", "ef_search", "expected_guc_params"),
    [
        ("strict_order", 40, {"ef_search": "40", "iterative_scan": "strict_order"}),
        ("relaxed_order", 100, {"ef_search": "100", "iterative_scan": "relaxed_order"}),
        ("off", 10, {"ef_search": "10", "iterative_scan": "off"}),
    ],
    ids=["strict-order", "relaxed-order", "off"],
)
async def test_search_by_cosine_distance_iterative_scan_and_ef_search_modes(
    iterative_scan: IterativeScanMode,
    ef_search: int,
    expected_guc_params: dict[str, str],
) -> None:
    """
    GIVEN an active filter, iterative_scan mode, and ef_search value
    WHEN search_by_cosine_distance is awaited
    THEN parameterized set_config runs unconditionally inside the transaction with stringified ef_search and iterative_scan.

    :param iterative_scan: Configured HNSW iterative scan mode.
    :param ef_search: Configured HNSW ef_search beam width.
    :param expected_guc_params: Expected bind parameters passed to set_config.
    """
    pool = _RecordingAsyncPool(fetchall_result=[{"filtered_candidates": 0, "id": None}])

    matches, filtered_candidates = await VectorStoreRepository(pool).search_by_cosine_distance(  # type: ignore[arg-type]
        _unit_vector(),
        k=5,
        filters=SearchFilters(year_min=2024, year_max=2024),
        iterative_scan=iterative_scan,
        ef_search=ef_search,
    )

    assert matches == []
    assert filtered_candidates == 0
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 2
    assert "set_config('hnsw.ef_search'" in pool.executed[0][0].as_string(None)
    assert pool.executed[0][1] == expected_guc_params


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
        (lambda repo: repo.search_by_cosine_distance([0.1] * 1536, k=0), r"k must be >= 1"),
        (lambda repo: repo.search_by_cosine_distance([], k=5), r"1536 dimensions"),
        (lambda repo: repo.search_by_cosine_distance([0.1] * 3, k=5), r"1536 dimensions"),
        (lambda repo: repo.search_hybrid("   ", [0.1] * 1536, k=5), r"query_text cannot be empty"),
        (lambda repo: repo.search_hybrid("FHIR", [0.1] * 1536, k=0), r"k must be >= 1"),
        (lambda repo: repo.search_hybrid("FHIR", [], k=5), r"1536 dimensions"),
        (lambda repo: repo.search_hybrid("FHIR", [0.1] * 3, k=5), r"1536 dimensions"),
    ],
    ids=[
        "find_blank_path",
        "persist_blank_path",
        "search_bad_k",
        "search_empty_vec",
        "search_bad_dims",
        "hybrid_blank_query",
        "hybrid_bad_k",
        "hybrid_empty_vec",
        "hybrid_bad_dims",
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


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("k", "expected_candidate_limit"),
    [(2, 20), (10, 40)],
    ids=["min-candidate-floor", "scaled-candidate-pool"],
)
async def test_search_hybrid_binds_cte_rrf_params_and_logs_without_raw_query(
    k: int,
    expected_candidate_limit: int,
) -> None:
    """
    GIVEN a non-blank query_text, 1536-dim query_vector, and no active filters
    WHEN search_hybrid is awaited
    THEN parameterized set_config and a single-CTE RRF query execute inside a transaction and emit PII-safe telemetry.

    :param k: Requested top-k result count.
    :param expected_candidate_limit: Expected per-leg candidate limit max(k * 4, 20).
    """
    expected = [
        ChunkMatch(
            id=21,
            document_id=9,
            source_path="transcripts/t-9.json",
            document_type="meeting_transcript",
            document_metadata={"transcript_id": "TR-9"},
            chunk_type="transcript_topic",
            content="HL7 FHIR R4 patient mapping",
            metadata={"transcript_id": "TR-9"},
            distance=None,
            score=1.0 / 61.0,
        )
    ]
    pool = _RecordingAsyncPool(fetchall_result=expected)

    with capture_logs() as logs:
        matches, filtered_candidates = await VectorStoreRepository(pool).search_hybrid(  # type: ignore[arg-type]
            "HL7 FHIR R4 mapping",
            _unit_vector(),
            k=k,
            filters=SearchFilters(),
            distance_threshold=0.55,
        )

    assert matches == expected
    assert filtered_candidates is None
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 2
    assert "set_config('hnsw.ef_search'" in pool.executed[0][0].as_string(None)
    assert pool.executed[0][1] == {"ef_search": "40", "iterative_scan": "off"}

    search_sql, params = pool.executed[1]
    sql_text = search_sql.as_string(None)
    assert "filtered_count_cte" not in sql_text
    assert "plainto_tsquery('english', %(query_text)s)" in sql_text
    assert "to_tsvector('english', c.content) @@ query_text_search_cte.query_text_tsquery" in sql_text
    assert sql_text.count("c.embedding IS NOT NULL") == 1
    assert sql_text.count("(c.embedding::halfvec(1536)) <=> %(query_halfvec)s <= %(distance_threshold)s") == 1
    assert "COALESCE(v.source_path, f.source_path) AS source_path" in sql_text
    assert "COALESCE(v.document_type, f.document_type) AS document_type" in sql_text
    assert "COALESCE(v.document_metadata, f.document_metadata) AS document_metadata" in sql_text
    assert "FULL OUTER JOIN fts_candidates_cte f ON v.id = f.id" in sql_text
    assert "ORDER BY score DESC, v.distance ASC NULLS LAST, id ASC" in sql_text

    assert isinstance(params, dict)
    assert set(params.keys()) == {"query_text", "query_halfvec", "candidate_limit", "rrf_k", "k", "distance_threshold"}
    assert params["query_text"] == "HL7 FHIR R4 mapping"
    assert isinstance(params["query_halfvec"], HalfVector)
    assert params["candidate_limit"] == expected_candidate_limit
    assert params["rrf_k"] == 60
    assert params["k"] == k
    assert params["distance_threshold"] == pytest.approx(0.55)

    search_logs = [entry for entry in logs if entry["event"] == "vector_chunks_searched"]
    assert len(search_logs) == 1
    assert search_logs[0]["mode"] == "hybrid"
    assert search_logs[0]["k"] == k
    assert search_logs[0]["distance_threshold"] == pytest.approx(0.55)
    assert search_logs[0]["has_filters"] is False
    assert search_logs[0]["iterative_scan"] == "off"
    assert search_logs[0]["ef_search"] == 40
    assert "HL7 FHIR R4" not in str(logs)


@pytest.mark.anyio
async def test_search_hybrid_applies_identical_filters_to_both_legs_and_iterative_scan() -> None:
    """
    GIVEN active SearchFilters across typed columns, JSONB @>, and year bounds
    WHEN search_hybrid is awaited with iterative_scan='relaxed_order' and ef_search=80
    THEN set_config runs in the transaction, both CTE legs bind identical filter predicates, and logs omit filter values.
    """
    filters = SearchFilters(
        document_types=["historical_budget"],
        chunk_types=["budget_component"],
        client_sectors=["healthcare"],
        main_technology="FHIR",
        year_min=2023,
        year_max=2025,
    )
    pool = _RecordingAsyncPool(fetchall_result=[{"filtered_candidates": 12, "id": None}])

    with capture_logs() as logs:
        matches, filtered_candidates = await VectorStoreRepository(pool).search_hybrid(  # type: ignore[arg-type]
            "HL7 FHIR R4",
            _unit_vector(),
            k=5,
            filters=filters,
            iterative_scan="relaxed_order",
            ef_search=80,
        )

    assert matches == []
    assert filtered_candidates == 12
    assert pool.rollback_flags == [False]
    assert len(pool.executed) == 2
    assert "set_config('hnsw.ef_search'" in pool.executed[0][0].as_string(None)
    assert pool.executed[0][1] == {"ef_search": "80", "iterative_scan": "relaxed_order"}

    search_sql, params = pool.executed[1]
    sql_text = search_sql.as_string(None)
    assert "filtered_count_cte AS (" in sql_text
    assert "LEFT JOIN hits_cte h ON TRUE" in sql_text
    assert sql_text.count("c.chunk_type = ANY(%(chunk_types)s)") == 3
    assert sql_text.count("d.document_type = ANY(%(document_types)s)") == 3
    assert sql_text.count("(d.metadata ->> 'client_sector') = ANY(%(client_sectors)s)") == 3
    assert sql_text.count("d.metadata @> %(doc_contains)s") == 3
    assert sql_text.count("jsonb_typeof(d.metadata -> 'year') = 'number'") == 3
    assert sql_text.count("(d.metadata ->> 'year')::integer >= %(year_min)s") == 3
    assert sql_text.count("(d.metadata ->> 'year')::integer <= %(year_max)s") == 3

    assert isinstance(params, dict)
    assert params["query_text"] == "HL7 FHIR R4"
    assert isinstance(params["query_halfvec"], HalfVector)
    assert params["chunk_types"] == ["budget_component"]
    assert params["document_types"] == ["historical_budget"]
    assert params["client_sectors"] == ["healthcare"]
    assert isinstance(params["doc_contains"], Jsonb)
    assert params["doc_contains"].obj == {"main_technology": "FHIR"}
    assert params["year_min"] == 2023
    assert params["year_max"] == 2025
    assert params["candidate_limit"] == 20
    assert params["rrf_k"] == 60
    assert params["k"] == 5

    serialized_logs = str(logs)
    for secret_value in ("HL7 FHIR R4", "healthcare", "FHIR"):
        assert secret_value not in serialized_logs


@pytest.mark.anyio
async def test_search_hybrid_binds_custom_rrf_k() -> None:
    """
    GIVEN a custom rrf_k value passed to search_hybrid
    WHEN search_hybrid executes
    THEN the custom rrf_k integer is bound in query parameters instead of the default 60.
    """
    pool = _RecordingAsyncPool(fetchall_result=[])

    matches, filtered_candidates = await VectorStoreRepository(pool).search_hybrid(  # type: ignore[arg-type]
        "OAuth2 banking API",
        _unit_vector(),
        k=5,
        rrf_k=25,
    )

    assert matches == []
    assert filtered_candidates is None
    _, params = pool.executed[1]
    assert isinstance(params, dict)
    assert params["rrf_k"] == 25
