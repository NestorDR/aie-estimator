# PostgreSQL Persistence & Migrations

## Overview

The persistence layer provides asynchronous raw-SQL PostgreSQL storage for offline ingestion job tracking (`ingestion_jobs`), idempotent quarantine records (`quarantined_records`), GDPR-auditable pseudonym mappings (`pseudonym_mappings`), and `pgvector` RAG storage (`documents`, `chunks`) under [`persistence/`](../backend/src/aie_estimator/foundation/persistence/__init__.py):

- **Pool Lifecycle**: [`database.py`](../backend/src/aie_estimator/foundation/persistence/database.py) wraps `psycopg_pool.AsyncConnectionPool` (`open_pool`, `close_pool`) using single-source [`Settings`](../backend/src/aie_estimator/settings.py) PostgreSQL fields (`postgres_host`, `postgres_port`, `postgres_user`, `postgres_password`, `postgres_db`, and `get_database_kwargs()`), registering `pgvector` codecs on every pooled connection via `configure=register_vector_async`.
- **Lifespan & DI**: [`Server.lifespan`](../backend/src/aie_estimator/server.py) stores the active pool on `app.state.db_pool` when `POSTGRES_PASSWORD` is configured, marks orphaned `pending`/`running` jobs as `failed`, skips initialization cleanly when unconfigured (`APP_ENV=test`), and maps `psycopg.Error` and `ConnectionError` to HTTP `503`. FastAPI dependencies [`get_db_pool`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), [`get_jobs_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), [`get_mappings_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), [`get_quarantined_records_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), and [`get_vector_store_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py) (re-exported via [`dependencies/__init__.py`](../backend/src/aie_estimator/dependencies/__init__.py)) resolve repositories from application state.
- **Repositories**: [`JobsRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/jobs.py), [`MappingsRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/mappings.py), [`QuarantinedRecordsRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/quarantine.py), and [`VectorStoreRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) execute `psycopg.sql` queries returning frozen Pydantic models (`Job`, `Mapping`, `QuarantinedRecord`, `Document`, `ChunkBaseModel`, `ChunkInsert`, `ChunkMatch`). `VectorStoreRepository` exposes `find_document_id`, single-transaction atomic `persist_document_with_chunks` (raising `DuplicateDocumentError` on `source_path` conflicts), and `search_by_cosine_distance` (`<=>`).
- **Versioned SQL Deltas**: [`migrate.py`](../backend/src/aie_estimator/foundation/persistence/migrate.py) runs ordered `.sql` scripts from [`foundation/persistence/migrations/`](../backend/src/aie_estimator/foundation/persistence/migrations/__init__.py) tracked in `schema_migrations` ([`0001_initial_schema.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0001_initial_schema.sql), [`0002_quarantine_and_validation_report.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0002_quarantine_and_validation_report.sql), [`0003_pgvector_documents_and_chunks.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0003_pgvector_documents_and_chunks.sql)). Migration `0003` activates `CREATE EXTENSION IF NOT EXISTS vector`, defines `public.documents` and `public.chunks` (`embedding vector(1536)` nullable, `ON DELETE CASCADE`) with 4 non-vector indexes (`UNIQUE` `ix_documents_source_path`, `ix_chunks_document_id`, `ix_chunks_chunk_type`, `ix_chunks_metadata_gin` using `GIN`), and creates `0` vector indexes (`HNSW` / `IVFFlat` deferred to Session 8 Live). Note: `CREATE EXTENSION IF NOT EXISTS vector` requires database `CREATE` privilege (or DBA pre-installation on restricted production roles).
- **Containers**: [`docker-compose.dev.yml`](../docker/docker-compose.dev.yml) and [`docker-compose.prod.yml`](../docker/docker-compose.prod.yml) provision `pgvector/pgvector:pg17` with `pgvector` precompiled and activated by migration `0003_pgvector_documents_and_chunks.sql`.

---

## Usage Examples

Start PostgreSQL in development and apply pending SQL migrations:

```bash
docker compose -f docker/docker-compose.dev.yml up -d postgres
uv --directory backend run python -m aie_estimator.foundation.persistence.migrate
```

Programmatic repository usage with an opened pool:

```python
job = await JobsRepository(pool).create("historical_budgets")
mapping = await MappingsRepository(pool).lookup_or_create(
    "PERSON",
    entity_hash,
    lambda: "Pseudonym Name",
)
doc_id = await VectorStoreRepository(pool).persist_document_with_chunks(
    source_path="budgets/sample.json",
    document_type="historical_budget",
    doc_metadata={"budget_id": "BUD-1"},
    chunks=[ChunkInsert(chunk_type="budget_component", content="...", embedding=vector)],
)
matches = await VectorStoreRepository(pool).search_by_cosine_distance(query_vector, k=5)
```

---

## Technical Considerations

1. **Windows `SelectorEventLoop` Compatibility**: `psycopg` 3 async connections reject Python 3.14's default `ProactorEventLoop` on Windows. Dev Uvicorn `--reload` already uses `SelectorEventLoop`; [`__main__.py`](../backend/src/aie_estimator/__main__.py) configures `loop="asyncio:SelectorEventLoop"` for non-reload Windows runs, and [`conftest.py`](../backend/tests/conftest.py) configures `anyio_backend` and `TestClient` `backend_options` with `loop_factory=asyncio.SelectorEventLoop` without deprecated event-loop policies.
2. **Wheel-Safe SQL Packaging**: [`migrate.py`](../backend/src/aie_estimator/foundation/persistence/migrate.py) loads `.sql` files via `importlib.resources.files("aie_estimator.foundation.persistence.migrations")` so migrations resolve inside [`../backend/Dockerfile`](../backend/Dockerfile)'s non-editable `uv_build` wheel. Migration scripts use pure PostgreSQL SQL without `psql` meta-commands (`\connect`).
3. **Zero DDL in Lifespan**: Schema migrations run explicitly via CLI rather than inside `Server.lifespan`, preventing multi-worker DDL lock contention and keeping app startup deterministic.
4. **Concurrency & Secret Hygiene**: `MappingsRepository.lookup_or_create` uses `INSERT ... ON CONFLICT (entity_type, original_hash) DO NOTHING RETURNING` with a `SELECT` fallback and atomic `source_names text[]` provenance appending to remain deterministic under parallel writers; neither pool startup nor repositories log `postgres_password` or plaintext PII.
5. **Bounded `pgvector` Codec Registration**: [`open_pool`](../backend/src/aie_estimator/foundation/persistence/database.py) passes `configure=register_vector_async` directly without a fallback wrapper and passes `timeout=DEFAULT_POOL_TIMEOUT_SECONDS` (10s) to `pool.open(wait=True, ...)`. Migrations must apply [`0003_pgvector_documents_and_chunks.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0003_pgvector_documents_and_chunks.sql) before starting the application; otherwise `psycopg_pool` logs `vector type not found in the database` warnings during retry and `open_pool` closes the pool and raises `ConnectionError` after the 10s timeout. Because `pgvector` registers `psycopg` adapters for `pgvector.Vector` and `numpy.ndarray` rather than plain `list[float]`, [`VectorStoreRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) wraps all non-`None` vector parameters in `pgvector.Vector(...)` and enforces `EMBEDDING_DIMENSIONS = 1536` before acquiring a connection.
6. **Atomic Vector Persistence & HNSW-Ready Ordering**: `VectorStoreRepository.persist_document_with_chunks` uses `INSERT ... ON CONFLICT (source_path) DO NOTHING RETURNING id` plus a same-transaction `SELECT` fallback (raising `DuplicateDocumentError`) so expected duplicates never abort the PostgreSQL transaction block, and batches chunks with `executemany` so any failure rolls back the `documents` row cleanly. `search_by_cosine_distance` orders solely by `embedding <=> %s ASC` without a secondary `id ASC` tie-breaker or `HALFVEC` cast so sequential scans remain compatible with future `vector_cosine_ops` HNSW index scans. Logs (`vector_document_persisted`, `vector_document_duplicate`, `vector_chunks_searched`) omit raw vectors and chunk text.
