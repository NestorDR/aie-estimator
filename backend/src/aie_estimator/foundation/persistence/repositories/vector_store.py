# src/aie_estimator/foundation/persistence/repositories/vector_store.py

"""
Async raw-SQL repository for ``public.documents`` and ``public.chunks`` vector persistence.

Owns single-transaction atomic document + chunk writes, race-safe ``source_path`` conflict
detection via ``INSERT ... ON CONFLICT DO NOTHING RETURNING``, explicit ``pgvector.Vector``
chunk persistence, and ``pgvector.HalfVector`` cosine-distance (``<=>``) retrieval aligned with
the ``halfvec_cosine_ops`` HNSW expression index.
"""

# --- Python Standard Library ---
from collections.abc import Sequence
from datetime import datetime
from typing import Any, ClassVar, Final

# --- Third Party Libraries ---
from pgvector import HalfVector, Vector
from psycopg.rows import class_row
from psycopg.sql import SQL, Composed, Identifier
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field
import structlog

# --- App modules ---
from aie_estimator.schemas.search import SearchFilters
from aie_estimator.settings import IterativeScanMode

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

EMBEDDING_DIMENSIONS: Final[int] = 1536


# region Models


class Document(BaseModel):
    """Immutable domain view of a ``documents`` row."""

    __tablename__: ClassVar[str] = "documents"

    model_config = ConfigDict(frozen=True)

    id: int
    source_path: str
    document_type: str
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
    """Immutable search result row returned by ``VectorStoreRepository.search_by_cosine_distance``."""

    id: int
    document_id: int
    distance: float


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
# Unconditional INNER JOIN keeps one SQL shape for unfiltered, filtered, and future hybrid queries.
_SEARCH_CHUNKS_SELECT_SQL: Final[Composed] = SQL(
    "SELECT c.id, c.document_id, c.chunk_type, c.content, c.metadata, "
    "(c.embedding::halfvec(1536)) <=> %s AS distance "
    "FROM {chunks_table} c "
    "INNER JOIN {documents_table} d ON d.id = c.document_id"
).format(chunks_table=CHUNKS_TABLE, documents_table=DOCUMENTS_TABLE)
_SEARCH_CHUNKS_ORDER_LIMIT_SQL: Final[SQL] = SQL(
    "ORDER BY (c.embedding::halfvec(1536)) <=> %s ASC LIMIT %s;"
)
# Allowlist GUC statements as static SQL literals because PostgreSQL SET LOCAL does not accept bind parameters.
_ITERATIVE_SCAN_SQL: Final[dict[IterativeScanMode, SQL | None]] = {
    "off": None,
    "strict_order": SQL("SET LOCAL hnsw.iterative_scan = 'strict_order';"),
    "relaxed_order": SQL("SET LOCAL hnsw.iterative_scan = 'relaxed_order';"),
}


def _build_filtered_search_query(filters: SearchFilters | None) -> tuple[Composed, list[Any]]:
    """
    Assemble the parameterized ``chunks INNER JOIN documents`` cosine search query and filter params.

    :param filters: Optional validated metadata filters.

    :return: Tuple of ``(composed_sql, filter_params)`` where ``filter_params`` binds the ``WHERE`` clause.
    """
    predicates: list[SQL] = [SQL("c.embedding IS NOT NULL")]
    filter_params: list[Any] = []

    if filters is not None:
        if filters.chunk_type is not None:
            predicates.append(SQL("c.chunk_type = %s"))
            filter_params.append(filters.chunk_type)
        if filters.document_type is not None:
            predicates.append(SQL("d.document_type = %s"))
            filter_params.append(filters.document_type)

        doc_contains: dict[str, Any] = {}
        if filters.client_sector is not None:
            doc_contains["client_sector"] = filters.client_sector
        if filters.main_technology is not None:
            doc_contains["main_technology"] = filters.main_technology
        if doc_contains:
            predicates.append(SQL("d.metadata @> %s"))
            filter_params.append(Jsonb(doc_contains))

        if filters.year_min is not None or filters.year_max is not None:
            # Guard numeric casts once so heterogeneous documents never fail with InvalidTextRepresentation.
            predicates.append(SQL("jsonb_typeof(d.metadata -> 'year') = 'number'"))
            if filters.year_min is not None:
                predicates.append(SQL("(d.metadata ->> 'year')::integer >= %s"))
                filter_params.append(filters.year_min)
            if filters.year_max is not None:
                predicates.append(SQL("(d.metadata ->> 'year')::integer <= %s"))
                filter_params.append(filters.year_max)

    where_clause = SQL(" AND ").join(predicates)
    composed = SQL("{select_sql} WHERE {where_clause} {order_limit_sql}").format(
        select_sql=_SEARCH_CHUNKS_SELECT_SQL,
        where_clause=where_clause,
        order_limit_sql=_SEARCH_CHUNKS_ORDER_LIMIT_SQL,
    )
    return composed, filter_params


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
        document_type: str,
        doc_metadata: dict[str, Any],
        chunks: Sequence[ChunkInsert],
    ) -> int:
        """
        Persist one document row and all its chunk rows atomically in a single transaction.

        :param source_path: Canonical unique source identifier.
        :param document_type: Document category (e.g., ``historical_budget``, ``transcript``).
        :param doc_metadata: JSONB metadata attached to the document row.
        :param chunks: Ordered chunk records to batch-insert under the document.

        :return: Created ``public.documents.id``.
        :raises ValueError: If ``source_path`` or ``document_type`` is blank.
        :raises DuplicateDocumentError: If ``source_path`` already exists in ``public.documents``.
        :raises RuntimeError: If conflict resolution fails to locate the colliding document row.
        """
        if not source_path.strip():
            raise ValueError("source_path cannot be empty.")
        if not document_type.strip():
            raise ValueError("document_type cannot be empty.")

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

    async def search_by_cosine_distance(
        self,
        query_vector: Sequence[float],
        *,
        k: int = 5,
        filters: SearchFilters | None = None,
        iterative_scan: IterativeScanMode = "strict_order",
    ) -> list[ChunkMatch]:
        """
        Return the top-``k`` non-null chunks ordered by ascending cosine distance (``<=>``).

        :param query_vector: Dense 1536-dimensional query embedding.
        :param k: Maximum number of nearest chunks to return (must be >= 1).
        :param filters: Optional relational and JSONB metadata filters.
        :param iterative_scan: pgvector ``hnsw.iterative_scan`` mode applied transaction-locally when filtered.

        :return: Ordered list of immutable ``ChunkMatch`` records.
        :raises ValueError: If ``k < 1``, ``query_vector`` does not have 1536 dimensions, or ``iterative_scan`` is invalid.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if len(query_vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(f"query_vector must have {EMBEDDING_DIMENSIONS} dimensions, got {len(query_vector)}.")
        if iterative_scan not in _ITERATIVE_SCAN_SQL:
            raise ValueError(f"Unsupported iterative_scan mode: {iterative_scan!r}.")

        active_fields = filters.active_field_names() if filters is not None else ()
        has_filters = bool(active_fields)
        filter_count = len(active_fields)
        effective_iterative_scan: IterativeScanMode = iterative_scan if has_filters else "off"
        scan_sql = _ITERATIVE_SCAN_SQL[effective_iterative_scan]

        search_sql, filter_params = _build_filtered_search_query(filters)
        # Bind HalfVector so PostgreSQL matches the (embedding::halfvec(1536)) expression index instead of falling back to Seq Scan.
        query_halfvec = HalfVector(query_vector)
        params: tuple[Any, ...] = (query_halfvec, *filter_params, query_halfvec, k)

        async with (
            self._pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=class_row(ChunkMatch)) as cur,
        ):
            if scan_sql is not None:
                # SET LOCAL scopes hnsw.iterative_scan to this transaction so pooled connections never retain it.
                await cur.execute(scan_sql)
            await cur.execute(search_sql, params)
            matches = await cur.fetchall()

        log.info(
            "vector_chunks_searched",
            k=k,
            results_count=len(matches),
            has_filters=has_filters,
            filter_count=filter_count,
            iterative_scan=effective_iterative_scan,
        )
        return matches
