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
# WHERE embedding IS NOT NULL excludes deferred-embedding rows; query_halfvec is bound twice (SELECT distance + ORDER BY).
_SEARCH_CHUNKS_COSINE_SQL: Final[Composed] = SQL(
    "SELECT id, document_id, chunk_type, content, metadata, (embedding::halfvec(1536)) <=> %s AS distance "
    "FROM {chunks_table} "
    "WHERE embedding IS NOT NULL "
    "ORDER BY (embedding::halfvec(1536)) <=> %s ASC "
    "LIMIT %s;"
).format(chunks_table=CHUNKS_TABLE)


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
    ) -> list[ChunkMatch]:
        """
        Return the top-``k`` non-null chunks ordered by ascending cosine distance (``<=>``).

        :param query_vector: Dense 1536-dimensional query embedding.
        :param k: Maximum number of nearest chunks to return (must be >= 1).

        :return: Ordered list of immutable ``ChunkMatch`` records.
        :raises ValueError: If ``k < 1`` or ``query_vector`` does not have 1536 dimensions.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if len(query_vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(f"query_vector must have {EMBEDDING_DIMENSIONS} dimensions, got {len(query_vector)}.")

        # Bind HalfVector so PostgreSQL matches the (embedding::halfvec(1536)) expression index instead of falling back to Seq Scan.
        query_halfvec = HalfVector(query_vector)
        async with self._pool.connection() as conn, conn.cursor(row_factory=class_row(ChunkMatch)) as cur:
            await cur.execute(_SEARCH_CHUNKS_COSINE_SQL, (query_halfvec, query_halfvec, k))
            matches = await cur.fetchall()

        log.info("vector_chunks_searched", k=k, results_count=len(matches))
        return matches
