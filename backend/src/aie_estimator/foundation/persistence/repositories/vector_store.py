# src/aie_estimator/foundation/persistence/repositories/vector_store.py

"""
Async raw-SQL repository for ``public.documents`` and ``public.chunks`` vector and hybrid persistence.

Owns single-transaction atomic document + chunk writes, race-safe ``source_path`` conflict
detection via ``INSERT ... ON CONFLICT DO NOTHING RETURNING``, explicit ``pgvector.Vector``
chunk persistence, ``pgvector.HalfVector`` cosine-distance (``<=>``) retrieval aligned with
the ``halfvec_cosine_ops`` HNSW expression index, and single-CTE hybrid RRF retrieval combining
dense cosine similarity with ``'english'`` full-text search.
"""

# --- Python Standard Library ---
from datetime import date, datetime
from typing import Any, ClassVar, Final, Literal

# --- Third Party Libraries ---
from pgvector import HalfVector, Vector
from psycopg.rows import class_row, dict_row
from psycopg.sql import SQL, Composed, Identifier
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field
import structlog

# --- App modules ---
from aie_estimator.schemas.embeddings import DocumentType
from aie_estimator.schemas.search import SearchFilters, SearchMode
from aie_estimator.settings import DEFAULT_HNSW_EF_SEARCH, DEFAULT_RETRIEVAL_RRF_K, IterativeScanMode

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

EMBEDDING_DIMENSIONS: Final[int] = 1536
_HYBRID_CANDIDATE_MULTIPLIER: Final[int] = 4
_MIN_HYBRID_CANDIDATES: Final[int] = 20


# region Models


class Document(BaseModel):
    """Immutable domain view of a ``documents`` row."""

    __tablename__: ClassVar[str] = "documents"

    model_config = ConfigDict(frozen=True)

    id: int
    source_path: str
    document_type: DocumentType
    ingested_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkBaseModel(BaseModel):
    """Shared immutable fields for ``chunks`` write payloads and search projections."""

    __tablename__: ClassVar[str] = "chunks"

    model_config = ConfigDict(frozen=True)

    chunk_type: str = Field(min_length=1)
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkInsert(ChunkBaseModel):
    """Immutable chunk payload accepted by ``VectorStoreRepository.persist_document_with_chunks``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding: list[float] | None = Field(
        default=None,
        min_length=EMBEDDING_DIMENSIONS,
        max_length=EMBEDDING_DIMENSIONS,
    )


class ChunkMatch(ChunkBaseModel):
    """Immutable search result row returned by ``VectorStoreRepository`` search methods."""

    id: int
    document_id: int
    source_path: str
    document_type: DocumentType
    document_metadata: dict[str, Any] = Field(default_factory=dict)
    # Cosine distance from the query vector (0 = identical, 2 = opposite; lower is better).
    # Always set in vector mode; can be None in hybrid mode when a chunk matched only by keyword search.
    distance: float | None = None
    # Combined relevance score computed by PostgreSQL in hybrid mode (higher is better; None in vector mode).
    # Uses RRF (Reciprocal Rank Fusion): 1 / (rrf_k + vector_rank) + 1 / (rrf_k + text_rank), with 0 for any list
    # the chunk did not match (for example, with default rrf_k=60, #1 in both lists scores 2/61 ~= 0.033; #1 in one list scores 1/61 ~= 0.016).
    score: float | None = None


# endregion Models


DOCUMENTS_TABLE: Final[Identifier] = Identifier("public", Document.__tablename__)
CHUNKS_TABLE: Final[Identifier] = Identifier("public", ChunkBaseModel.__tablename__)

_SELECT_DOCUMENT_ID_SQL: Final[Composed] = SQL(
    "SELECT id FROM {documents_table} WHERE source_path = %s;"
).format(documents_table=DOCUMENTS_TABLE)

# ON CONFLICT DO NOTHING keeps the PostgreSQL transaction un-aborted so the fallback SELECT runs without a SAVEPOINT.
_INSERT_DOCUMENT_SQL: Final[Composed] = SQL(
    "INSERT INTO {documents_table} (source_path, document_type, metadata) "
    "VALUES (%s, %s, %s) "
    "ON CONFLICT (source_path) DO NOTHING "
    "RETURNING id;"
).format(documents_table=DOCUMENTS_TABLE)

_INSERT_CHUNK_SQL: Final[Composed] = SQL(
    "INSERT INTO {chunks_table} (document_id, chunk_type, content, embedding, metadata) "
    "VALUES (%s, %s, %s, %s, %s);"
).format(chunks_table=CHUNKS_TABLE)

# Single-expression ORDER BY matches ix_chunks_embedding_hnsw_halfvec_cosine for HNSW Index Scan eligibility.
# Unconditional INNER JOIN keeps one SQL shape for both unfiltered and filtered searches.
_SEARCH_CHUNKS_SELECT_SQL: Final[Composed] = SQL(
    "SELECT c.id, c.document_id, d.source_path, d.document_type, d.metadata AS document_metadata, "
    "c.chunk_type, c.content, c.metadata, "
    "(c.embedding::halfvec(1536)) <=> %(query_halfvec)s AS distance "
    "FROM {chunks_table} c "
    "INNER JOIN {documents_table} d ON d.id = c.document_id"
).format(chunks_table=CHUNKS_TABLE, documents_table=DOCUMENTS_TABLE)
_DISTANCE_THRESHOLD_PREDICATE_SQL: Final[SQL] = SQL(
    "(c.embedding::halfvec(1536)) <=> %(query_halfvec)s <= %(distance_threshold)s"
)
_SEARCH_CHUNKS_ORDER_LIMIT_CLAUSE_SQL: Final[SQL] = SQL(
    "ORDER BY (c.embedding::halfvec(1536)) <=> %(query_halfvec)s ASC LIMIT %(k)s"
)
_FILTERED_COUNT_CTE_SQL: Final[SQL] = SQL(
    "filtered_count_cte AS ("
    "SELECT COUNT(*)::int AS filtered_candidates "
    "FROM {chunks_table} c "
    "INNER JOIN {documents_table} d ON d.id = c.document_id "
    "WHERE {filter_where}"
    ")"
)
# Parameterized set_config(..., true) applies both transaction-local HNSW GUCs in one round-trip,
# preventing server-level GUC drift and guaranteeing reset on commit or rollback.
# GUC: `Grand Unified Configuration` is PostgreSQL's global configuration system for runtime parameters.
_SET_HNSW_SEARCH_GUCS_SQL: Final[SQL] = SQL(
    "SELECT set_config('hnsw.ef_search', %(ef_search)s, true), "
    "set_config('hnsw.iterative_scan', %(iterative_scan)s, true);"
)

# HYBRID SEARCH DESIGN NOTES:
# The hybrid search query uses a single CTE with two legs:
# - one for vector similarity (semantic search) and
# - one for full-text search (keyword/lexical search), and
# - combines their ranks using Reciprocal Rank Fusion (RRF).

# FULL OUTER JOIN + COALESCE keeps results from both sides:
#  1. if full-text search finds 0 matches, we still return vector results in their original order;
#  2. if a chunk only matches full-text search, we still keep it (distance=None).

# Full-text search design note:
# - plainto_tsquery('english', ...) is chosen over websearch_to_tsquery because users write plain prose, not
#   Google-style `-exclusion` / `"quotes"` operator syntax, and it never raises syntax errors on punctuation.
# - This query uses `to_tsvector('english', c.content)` matching `ix_chunks_content_fts_gin`,
#   which was created concurrently without storing `to_tsvector('english', content)` in the table (no extra storage).
# - When scoring with `ts_rank_cd`, PostgreSQL only recomputes/tokenizes `to_tsvector('english', c.content)`
#   once at query time for rows that already matched `@@` (where GIN index is used); and
#   `ROW_NUMBER() OVER (ORDER BY ...)` shares its sort key with the outer `ORDER BY`,
#   so `to_tsvector` is recomputed only once.
# - Trade-off: the expression index is negligible for a small/medium corpus (thousands of short chunks), 
#   whereas for a large read-heavy corpus with high-hit lexical queries, a stored `to_tsvector('english', c.content)`
#   column + GIN index is optimal because it avoids re-tokenizing matched rows during `ts_rank_cd` and 
#   prevents index-expression drift (best added at table creation).
_HYBRID_BODY_SQL: Final[SQL] = SQL(
    "query_text_search_cte AS ("
    "SELECT plainto_tsquery('english', %(query_text)s) AS query_text_tsquery"
    "), "
    "vector_candidates_cte AS ("
    "SELECT c.id, c.document_id, d.source_path, d.document_type, d.metadata AS document_metadata, "
    "c.chunk_type, c.content, c.metadata, "
    "(c.embedding::halfvec(1536)) <=> %(query_halfvec)s AS distance, "
    "ROW_NUMBER() OVER (ORDER BY (c.embedding::halfvec(1536)) <=> %(query_halfvec)s ASC) AS vec_rank "
    "FROM {chunks_table} c "
    "INNER JOIN {documents_table} d ON d.id = c.document_id "
    "WHERE {vector_where} "
    "ORDER BY (c.embedding::halfvec(1536)) <=> %(query_halfvec)s ASC "
    "LIMIT %(candidate_limit)s"
    "), "
    "fts_candidates_cte AS ("
    "SELECT c.id, c.document_id, d.source_path, d.document_type, d.metadata AS document_metadata, "
    "c.chunk_type, c.content, c.metadata, "
    "ROW_NUMBER() OVER ("
    "ORDER BY ts_rank_cd(to_tsvector('english', c.content), query_text_search_cte.query_text_tsquery) DESC, c.id ASC"
    ") AS fts_rank "
    "FROM {chunks_table} c "
    "INNER JOIN {documents_table} d ON d.id = c.document_id "
    "CROSS JOIN query_text_search_cte "
    "WHERE {fts_where} "
    "ORDER BY ts_rank_cd(to_tsvector('english', c.content), query_text_search_cte.query_text_tsquery) DESC, c.id ASC "
    "LIMIT %(candidate_limit)s"
    ")"
)
_HYBRID_SELECT_SQL: Final[SQL] = SQL(
    "SELECT "
    "COALESCE(v.id, f.id) AS id, "
    "COALESCE(v.document_id, f.document_id) AS document_id, "
    "COALESCE(v.source_path, f.source_path) AS source_path, "
    "COALESCE(v.document_type, f.document_type) AS document_type, "
    "COALESCE(v.document_metadata, f.document_metadata) AS document_metadata, "
    "COALESCE(v.chunk_type, f.chunk_type) AS chunk_type, "
    "COALESCE(v.content, f.content) AS content, "
    "COALESCE(v.metadata, f.metadata) AS metadata, "
    "v.distance AS distance, "
    "(COALESCE(1.0 / (%(rrf_k)s + v.vec_rank), 0.0) + COALESCE(1.0 / (%(rrf_k)s + f.fts_rank), 0.0))::float8 AS score "
    "FROM vector_candidates_cte v "
    "FULL OUTER JOIN fts_candidates_cte f ON v.id = f.id "
    "ORDER BY score DESC, v.distance ASC NULLS LAST, id ASC "
    "LIMIT %(k)s"
)
_HYBRID_SEARCH_TEMPLATE_SQL: Final[SQL] = SQL("WITH {hybrid_body} {hybrid_select};")
_FILTERED_HYBRID_SEARCH_TEMPLATE_SQL: Final[SQL] = SQL(
    "WITH {filtered_count_cte}, {hybrid_body}, hits_cte AS ({hybrid_select}) "
    "SELECT fc.filtered_candidates, h.* "
    "FROM filtered_count_cte fc "
    "LEFT JOIN hits_cte h ON TRUE "
    "ORDER BY h.score DESC NULLS LAST, h.distance ASC NULLS LAST, h.id ASC;"
)


def _build_filter_predicates(filters: SearchFilters | None) -> tuple[list[SQL], dict[str, Any]]:
    """
    Build shared parameterized relational and JSONB filter predicates for chunk search queries.

    :param filters: Optional validated metadata filters.

    :return: Tuple of ``(predicates, filter_params)`` for ``WHERE`` clause composition.
    """
    if filters is None:
        return [], {}

    predicates: list[SQL] = []
    filter_params: dict[str, Any] = {}

    if filters.chunk_types is not None:
        predicates.append(SQL("c.chunk_type = ANY(%(chunk_types)s)"))
        filter_params["chunk_types"] = list(filters.chunk_types)
    if filters.document_types is not None:
        predicates.append(SQL("d.document_type = ANY(%(document_types)s)"))
        filter_params["document_types"] = list(filters.document_types)

    # Combine single-value document metadata filters into one JSONB check (@> means "contains") so PostgreSQL can use the GIN index.
    doc_contains = {
        key: value
        for key in ("main_technology", "country")
        if (value := getattr(filters, key)) is not None
    }
    if doc_contains:
        predicates.append(SQL("d.metadata @> %(doc_contains)s"))
        filter_params["doc_contains"] = Jsonb(doc_contains)

    # Use = ANY(...) for multi-value sector filtering because JSONB @> (contains) cannot match a list of alternative values.
    if filters.client_sectors is not None:
        predicates.append(SQL("(d.metadata ->> 'client_sector') = ANY(%(client_sectors)s)"))
        filter_params["client_sectors"] = list(filters.client_sectors)

    # Filter chunk-level complexity via JSONB @> (contains), so PostgreSQL can use the chunks metadata GIN index.
    if filters.complexity is not None:
        predicates.append(SQL("c.metadata @> %(chunk_contains)s"))
        filter_params["chunk_contains"] = Jsonb({"complexity": filters.complexity})

    # ?| checks whether a JSONB array shares any string with a text[] list; guard non-array values first
    # and cast %(tech_stack)s::text[] explicitly so psycopg v3 binds a PostgreSQL text array.
    if filters.tech_stack is not None:
        predicates.append(
            SQL(
                "jsonb_typeof(c.metadata -> 'tech_stack') = 'array' "
                "AND (c.metadata -> 'tech_stack') ?| %(tech_stack)s::text[]"
            )
        )
        filter_params["tech_stack"] = list(filters.tech_stack)

    if filters.year_min is not None or filters.year_max is not None:
        budget_clauses: list[SQL] = [
            SQL("d.document_type = 'historical_budget'"),
            SQL("jsonb_typeof(d.metadata -> 'year') = 'number'"),
        ]
        transcript_clauses: list[SQL] = [
            SQL("d.document_type = 'meeting_transcript'"),
            # Regex guard prevents malformed non-ISO strings from failing the ::date cast.
            SQL("(d.metadata ->> 'meeting_date') ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$'"),
        ]
        if filters.year_min is not None:
            budget_clauses.append(SQL("(d.metadata ->> 'year')::integer >= %(year_min)s"))
            transcript_clauses.append(SQL("(d.metadata ->> 'meeting_date')::date >= %(year_min_date)s"))
            filter_params["year_min"] = filters.year_min
            filter_params["year_min_date"] = date(filters.year_min, 1, 1)
        if filters.year_max is not None:
            budget_clauses.append(SQL("(d.metadata ->> 'year')::integer <= %(year_max)s"))
            transcript_clauses.append(SQL("(d.metadata ->> 'meeting_date')::date <= %(year_max_date)s"))
            filter_params["year_max"] = filters.year_max
            filter_params["year_max_date"] = date(filters.year_max, 12, 31)

        # Keep undated technical_doc rows eligible when filtering historical records by year.
        predicates.append(
            SQL("(({budget_group}) OR ({transcript_group}) OR d.document_type = 'technical_doc')").format(
                budget_group=SQL(" AND ").join(budget_clauses),
                transcript_group=SQL(" AND ").join(transcript_clauses),
            )
        )

    return predicates, filter_params


def _build_filtered_count_cte(filter_predicates: list[SQL]) -> Composed:
    """
    Build the single-row ``filtered_count_cte`` measuring pre-threshold filter cardinality.

    :param filter_predicates: Non-empty list of SQL predicates excluding ``distance_threshold``.

    :return: Composed CTE fragment yielding ``filtered_candidates``.
    """
    return _FILTERED_COUNT_CTE_SQL.format(
        chunks_table=CHUNKS_TABLE,
        documents_table=DOCUMENTS_TABLE,
        filter_where=SQL(" AND ").join(filter_predicates),
    )


def _build_filtered_search_query(
    filters: SearchFilters | None,
    *,
    distance_threshold: float | None = None,
) -> tuple[Composed, dict[str, Any]]:
    """
    Assemble the parameterized ``chunks INNER JOIN documents`` cosine search query and filter params.

    When metadata filters are active, wraps the query in a 1-row ``filtered_count_cte`` ``LEFT JOIN``
    so pre-threshold cardinality is returned in one round-trip even on zero hits.

    :param filters: Optional validated metadata filters.
    :param distance_threshold: Optional maximum cosine distance cutoff pushed into SQL ``WHERE``.

    :return: Tuple of ``(composed_sql, filter_params)`` where ``filter_params`` binds the ``WHERE`` clause.
    """
    filter_predicates, filter_params = _build_filter_predicates(filters)
    where_predicates = [SQL("c.embedding IS NOT NULL"), *filter_predicates]
    if distance_threshold is not None:
        where_predicates.append(_DISTANCE_THRESHOLD_PREDICATE_SQL)
    where_clause = SQL(" AND ").join(where_predicates)
    hits_query = SQL("{select_sql} WHERE {where_clause} {order_limit_sql}").format(
        select_sql=_SEARCH_CHUNKS_SELECT_SQL,
        where_clause=where_clause,
        order_limit_sql=_SEARCH_CHUNKS_ORDER_LIMIT_CLAUSE_SQL,
    )
    if not filter_predicates:
        return SQL("{hits_query};").format(hits_query=hits_query), filter_params

    # LEFT JOIN from the 1-row count CTE on TRUE preserves filtered_candidates even when hits_cte returns 0 rows.
    composed = SQL(
        "WITH {filtered_count_cte}, hits_cte AS ({hits_query}) "
        "SELECT fc.filtered_candidates, h.* "
        "FROM filtered_count_cte fc "
        "LEFT JOIN hits_cte h ON TRUE "
        "ORDER BY h.distance ASC NULLS LAST, h.id ASC;"
    ).format(
        filtered_count_cte=_build_filtered_count_cte(filter_predicates),
        hits_query=hits_query,
    )
    return composed, filter_params


def _build_hybrid_search_query(
    filters: SearchFilters | None,
    *,
    distance_threshold: float | None = None,
) -> tuple[Composed, dict[str, Any]]:
    """
    Assemble the single-CTE hybrid vector + English full-text RRF query and shared filter params.

    When metadata filters are active, includes ``filtered_count_cte`` ``LEFT JOIN``ed on ``TRUE``
    so pre-threshold cardinality is returned alongside RRF hits in one round-trip.

    :param filters: Optional validated metadata filters applied identically to both CTE legs.
    :param distance_threshold: Optional maximum cosine distance cutoff applied only to ``vector_candidates_cte``.

    :return: Tuple of ``(composed_sql, filter_params)`` where ``filter_params`` binds shared filters.
    """
    filter_predicates, filter_params = _build_filter_predicates(filters)
    vector_predicates = [SQL("c.embedding IS NOT NULL"), *filter_predicates]
    if distance_threshold is not None:
        # Apply the distance limit only to vector matches so keyword-only full-text matches (distance=None) are still returned.
        vector_predicates.append(_DISTANCE_THRESHOLD_PREDICATE_SQL)
    vector_where = SQL(" AND ").join(vector_predicates)
    # Expression to_tsvector('english', c.content) must match ix_chunks_content_fts_gin so PostgreSQL selects GIN.
    fts_where = SQL(" AND ").join([SQL("to_tsvector('english', c.content) @@ query_text_search_cte.query_text_tsquery"), *filter_predicates])
    hybrid_body = _HYBRID_BODY_SQL.format(
        chunks_table=CHUNKS_TABLE,
        documents_table=DOCUMENTS_TABLE,
        vector_where=vector_where,
        fts_where=fts_where,
    )
    if not filter_predicates:
        composed = _HYBRID_SEARCH_TEMPLATE_SQL.format(
            hybrid_body=hybrid_body,
            hybrid_select=_HYBRID_SELECT_SQL,
        )
        return composed, filter_params

    composed = _FILTERED_HYBRID_SEARCH_TEMPLATE_SQL.format(
        filtered_count_cte=_build_filtered_count_cte(filter_predicates),
        hybrid_body=hybrid_body,
        hybrid_select=_HYBRID_SELECT_SQL,
    )
    return composed, filter_params


def _validate_search_inputs(
    *,
    k: int,
    query_vector: list[float],
    query_text: str | None = None,
) -> None:
    """
    Validate repository search inputs before acquiring a pooled database connection.

    :param k: Requested top-k result count.
    :param query_vector: Dense query embedding.
    :param query_text: Optional raw query text required for hybrid search.

    :raises ValueError: When any argument violates search preconditions.
    """
    if query_text is not None and not query_text.strip():
        raise ValueError("query_text cannot be empty.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if len(query_vector) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"query_vector must have {EMBEDDING_DIMENSIONS} dimensions, got {len(query_vector)}.")


class DuplicateDocumentError(Exception):
    """Raised when inserting a document whose ``source_path`` already exists."""

    def __init__(self, *, source_path: str, document_id: int) -> None:
        """
        Initialize the conflict error with the colliding source path and existing ID.

        :param source_path: Canonical unique source identifier that collided.
        :param document_id: Existing ``public.documents.id`` for ``source_path``.
        """
        self.source_path = source_path
        self.document_id = document_id
        super().__init__(f"Document already ingested for source_path '{source_path}' (document_id={document_id}).")


class VectorStoreRepository:
    """Async raw-SQL repository managing ``public.documents`` and ``public.chunks``."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        """
        Initialize the repository with an active asynchronous connection pool.

        :param pool: Opened psycopg AsyncConnectionPool instance with pgvector codecs registered.
        """
        self._pool = pool

    async def find_document_id(self, source_path: str) -> int | None:
        """
        Look up an existing document ID by canonical ``source_path``.

        :param source_path: Canonical source identifier to check before embedding.

        :return: Matching ``documents.id``, or None if not yet ingested.
        :raises ValueError: If ``source_path`` is blank.
        """
        if not source_path.strip():
            raise ValueError("source_path cannot be empty.")

        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(_SELECT_DOCUMENT_ID_SQL, (source_path,))
            row = await cur.fetchone()
        return int(row[0]) if row is not None else None

    async def persist_document_with_chunks(
        self,
        *,
        source_path: str,
        document_type: DocumentType,
        doc_metadata: dict[str, Any],
        chunks: list[ChunkInsert],
    ) -> int:
        """
        Persist one document row and all its chunk rows atomically in a single transaction.

        :param source_path: Canonical unique source identifier.
        :param document_type: Document category (e.g., ``historical_budget``, ``meeting_transcript``).
        :param doc_metadata: JSONB metadata attached to the document row.
        :param chunks: Ordered chunk records to batch-insert under the document.

        :return: Created ``public.documents.id``.
        :raises ValueError: If ``source_path`` is blank.
        :raises DuplicateDocumentError: If ``source_path`` already exists in ``public.documents``.
        :raises RuntimeError: If conflict resolution fails to locate the colliding document row.
        """
        if not source_path.strip():
            raise ValueError("source_path cannot be empty.")

        # Re-query within the same un-aborted transaction because ON CONFLICT DO NOTHING suppresses RETURNING id on collisions.
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(_INSERT_DOCUMENT_SQL, (source_path, document_type, Jsonb(doc_metadata)))
            inserted_row = await cur.fetchone()

            if inserted_row is None:
                await cur.execute(_SELECT_DOCUMENT_ID_SQL, (source_path,))
                existing_row = await cur.fetchone()
                if existing_row is None:
                    raise RuntimeError(f"Failed to resolve existing document_id for source_path '{source_path}'.")
                existing_id = int(existing_row[0])
                log.info("vector_document_duplicate", document_id=existing_id, source_path=source_path)
                raise DuplicateDocumentError(source_path=source_path, document_id=existing_id)

            document_id = int(inserted_row[0])
            if chunks:
                chunk_params = [
                    (
                        document_id,
                        chunk.chunk_type,
                        chunk.content,
                        # psycopg adapts plain list[float] as float8[], so non-None embeddings must be wrapped in pgvector.Vector.
                        Vector(chunk.embedding) if chunk.embedding is not None else None,
                        Jsonb(chunk.metadata),
                    )
                    for chunk in chunks
                ]
                await cur.executemany(_INSERT_CHUNK_SQL, chunk_params)

        log.info(
            "vector_document_persisted",
            document_id=document_id,
            source_path=source_path,
            document_type=document_type,
            chunks_count=len(chunks),
        )
        return document_id

    async def _execute_chunk_search(
        self,
        *,
        mode: SearchMode,
        search_sql: Composed,
        params: dict[str, Any],
        k: int,
        filters: SearchFilters | None,
        distance_threshold: float | None,
        iterative_scan: IterativeScanMode,
        ef_search: int,
    ) -> tuple[list[ChunkMatch], int | None]:
        """
        Execute a parameterized search query inside a transaction with transaction-local HNSW GUCs.

        :param mode: Retrieval mode label for structured telemetry.
        :param search_sql: Composed parameterized SQL query returning ``ChunkMatch`` columns.
        :param params: Named query bind parameters.
        :param k: Requested maximum result count.
        :param filters: Optional metadata filters controlling ``hnsw.iterative_scan`` and cardinality counting.
        :param distance_threshold: Optional cosine distance cutoff recorded in telemetry.
        :param iterative_scan: Configured ``hnsw.iterative_scan`` mode when filters are active.
        :param ef_search: Configured ``hnsw.ef_search`` beam width for this transaction.

        :return: Tuple of ``(matches, filtered_candidates)`` where ``filtered_candidates`` is ``None`` when unfiltered.
        """
        active_fields = filters.active_field_names() if filters is not None else ()
        has_filters = bool(active_fields)
        filter_count = len(active_fields)
        effective_iterative_scan: IterativeScanMode = iterative_scan if has_filters else "off"
        guc_params = {
            # HNSW ef_search (ef = exploration factor) controls the candidate list size; 40 is the pgvector and application default.
            "ef_search": str(ef_search),
            # HNSW iterative scans continue searching when filters leave too few results ("off", "strict_order", "relaxed_order").
            "iterative_scan": effective_iterative_scan,
        }

        async with self._pool.connection() as conn, conn.transaction():
            if has_filters:
                async with conn.cursor(row_factory=dict_row) as cur:
                    # set_config(..., true) scopes both GUCs to the current transaction in one round-trip.
                    await cur.execute(_SET_HNSW_SEARCH_GUCS_SQL, guc_params)
                    await cur.execute(search_sql, params)
                    rows = await cur.fetchall()
                filtered_candidates: int | None = int(rows[0]["filtered_candidates"]) if rows else 0
                matches = [
                    ChunkMatch.model_validate({key: val for key, val in row.items() if key != "filtered_candidates"})
                    for row in rows
                    if row["id"] is not None
                ]
            else:
                async with conn.cursor(row_factory=class_row(ChunkMatch)) as cur:
                    await cur.execute(_SET_HNSW_SEARCH_GUCS_SQL, guc_params)
                    await cur.execute(search_sql, params)
                    matches = await cur.fetchall()
                filtered_candidates = None

        empty_reason: Literal["filters_matched_zero", "threshold_excluded_all"] | None = None
        log_fn = log.info
        if has_filters and filtered_candidates == 0:
            empty_reason = "filters_matched_zero"
            log_fn = log.warning
        elif has_filters and filtered_candidates is not None and filtered_candidates > 0 and not matches:
            empty_reason = "threshold_excluded_all"

        log_fn(
            "vector_chunks_searched",
            mode=mode,
            k=k,
            results_count=len(matches),
            filtered_candidates=filtered_candidates,
            empty_reason=empty_reason,
            distance_threshold=distance_threshold,
            has_filters=has_filters,
            filter_count=filter_count,
            iterative_scan=effective_iterative_scan,
            ef_search=ef_search,
        )
        return matches, filtered_candidates

    async def search_by_cosine_distance(
        self,
        query_vector: list[float],
        *,
        k: int = 5,
        filters: SearchFilters | None = None,
        distance_threshold: float | None = None,
        iterative_scan: IterativeScanMode = "strict_order",
        ef_search: int = DEFAULT_HNSW_EF_SEARCH,
    ) -> tuple[list[ChunkMatch], int | None]:
        """
        Return the top-``k`` non-null chunks ordered by ascending cosine distance (``<=>``) and pre-threshold count.

        :param query_vector: Dense 1536-dimensional query embedding.
        :param k: Maximum number of nearest chunks to return (must be >= 1).
        :param filters: Optional relational and JSONB metadata filters.
        :param distance_threshold: Optional maximum cosine distance cutoff pushed into SQL ``WHERE``.
        :param iterative_scan: pgvector ``hnsw.iterative_scan`` mode applied transaction-locally when filtered.
        :param ef_search: pgvector ``hnsw.ef_search`` beam width applied transaction-locally.

        :return: Tuple of ``(matches, filtered_candidates)`` where ``filtered_candidates`` is ``None`` when unfiltered.
        :raises ValueError: If ``k < 1`` or ``query_vector`` does not have 1536 dimensions.
        """
        _validate_search_inputs(k=k, query_vector=query_vector)
        search_sql, filter_params = _build_filtered_search_query(
            filters,
            distance_threshold=distance_threshold,
        )
        # Bind HalfVector so PostgreSQL matches the (embedding::halfvec(1536)) expression index instead of falling back to Seq Scan.
        params: dict[str, Any] = {
            "query_halfvec": HalfVector(query_vector),
            "k": k,
            **filter_params,
        }
        if distance_threshold is not None:
            params["distance_threshold"] = distance_threshold
        return await self._execute_chunk_search(
            mode="vector",
            search_sql=search_sql,
            params=params,
            k=k,
            filters=filters,
            distance_threshold=distance_threshold,
            iterative_scan=iterative_scan,
            ef_search=ef_search,
        )

    async def search_hybrid(
        self,
        query_text: str,
        query_vector: list[float],
        *,
        k: int = 5,
        filters: SearchFilters | None = None,
        distance_threshold: float | None = None,
        iterative_scan: IterativeScanMode = "strict_order",
        ef_search: int = DEFAULT_HNSW_EF_SEARCH,
        rrf_k: int = DEFAULT_RETRIEVAL_RRF_K,
    ) -> tuple[list[ChunkMatch], int | None]:
        """
        Fuse dense ``halfvec(1536)`` cosine search and English full-text search via Reciprocal Rank Fusion (RRF).

        :param query_text: Non-blank search query parsed with ``plainto_tsquery('english', ...)``.
        :param query_vector: Dense 1536-dimensional query embedding.
        :param k: Maximum number of matching chunks to return (must be >= 1).
        :param filters: Optional relational and JSONB metadata filters applied to both legs.
        :param distance_threshold: Optional maximum cosine distance cutoff applied to dense vector candidates only.
        :param iterative_scan: pgvector ``hnsw.iterative_scan`` mode applied transaction-locally when filtered.
        :param ef_search: pgvector ``hnsw.ef_search`` beam width applied transaction-locally.
        :param rrf_k: RRF smoothing constant added to each leg's 1-based rank (default ``60``).

        :return: Tuple of ``(matches, filtered_candidates)`` sorted by descending RRF ``score``, with ``filtered_candidates`` ``None`` when unfiltered.
        :raises ValueError: If ``query_text`` is blank, ``k < 1``, or ``query_vector`` is not 1536-dim.
        """
        _validate_search_inputs(
            k=k,
            query_vector=query_vector,
            query_text=query_text,
        )
        search_sql, filter_params = _build_hybrid_search_query(
            filters,
            distance_threshold=distance_threshold,
        )

        # Hybrid search runs two separate ranked queries (vector similarity and full-text match) and combines their ranks via RRF.
        # Fetching only k rows from each query would drop chunks that rank high in one search (e.g., #1 on an exact acronym)
        # but just outside top-k in the other; max(k * 4, 20) gives both lists enough overlap to combine accurately while keeping each CTE bounded.

        # RRF (Reciprocal Rank Fusion) combines vector and full-text lists using ordinal rank positions:
        #   score = COALESCE(1.0 / (rrf_k + vec_rank), 0.0) + COALESCE(1.0 / (rrf_k + fts_rank), 0.0)
        # where:
        #   - vec_rank (vector rank): 1-based position (1, 2, 3, ...) in the cosine-distance candidate list (1 = closest embedding).
        #   - fts_rank (full-text search rank): 1-based position (1, 2, 3, ...) in the PostgreSQL full-text search (ts_rank_cd) candidate list (1 = best keyword match).
        #   - When a chunk appears in only one list, its rank in the other is NULL and contributes 0.0 via COALESCE(..., 0.0).
        # Rank-based fusion avoids fragile min-max normalization or corpus-specific weights across incompatible scales
        # (cosine distance in [0, 2] where lower is better vs. unbounded ts_rank_cd where higher is better).
        # Default rrf_k = 60 (DEFAULT_RETRIEVAL_RRF_K) is the standard damping constant: it smooths the gap between rank #1 and #2/#3 so a single-leg
        # spike (1/61 = 0.01639) is beaten by a chunk corroborated across both searches (#3 + #2 = 0.03200).
        
        candidate_limit = max(k * _HYBRID_CANDIDATE_MULTIPLIER, _MIN_HYBRID_CANDIDATES)
        params: dict[str, Any] = {
            "query_text": query_text,
            "query_halfvec": HalfVector(query_vector),
            "candidate_limit": candidate_limit,
            "rrf_k": rrf_k,
            "k": k,
            **filter_params,
        }
        if distance_threshold is not None:
            params["distance_threshold"] = distance_threshold
        return await self._execute_chunk_search(
            mode="hybrid",
            search_sql=search_sql,
            params=params,
            k=k,
            filters=filters,
            distance_threshold=distance_threshold,
            iterative_scan=iterative_scan,
            ef_search=ef_search,
        )
