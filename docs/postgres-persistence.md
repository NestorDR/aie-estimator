# PostgreSQL Persistence & Migrations

## Overview

The persistence layer provides asynchronous raw-SQL PostgreSQL storage for offline ingestion job tracking (`ingestion_jobs`), idempotent quarantine records (`quarantined_records`), GDPR-auditable pseudonym mappings (`pseudonym_mappings`), and `pgvector` RAG storage (`documents`, `chunks`) under [`persistence/`](../backend/src/aie_estimator/foundation/persistence/__init__.py):

- **Pool Lifecycle**: [`database.py`](../backend/src/aie_estimator/foundation/persistence/database.py) wraps `psycopg_pool.AsyncConnectionPool` (`open_pool`, `close_pool`) using single-source [`Settings`](../backend/src/aie_estimator/settings.py) PostgreSQL fields (`postgres_host`, `postgres_port`, `postgres_user`, `postgres_password`, `postgres_db`, and `get_database_kwargs()`), registering `pgvector` codecs on every pooled connection via `configure=register_vector_async`.
- **Lifespan & DI**: [`Server.lifespan`](../backend/src/aie_estimator/server.py) stores the active pool on `app.state.db_pool` when `POSTGRES_PASSWORD` is configured, marks orphaned `pending`/`running` jobs as `failed`, skips initialization cleanly when unconfigured (`APP_ENV=test`), and maps `psycopg.Error` and `ConnectionError` to HTTP `503`. FastAPI dependencies [`get_db_pool`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), [`get_jobs_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), [`get_mappings_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), [`get_quarantined_records_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py), and [`get_vector_store_repository`](../backend/src/aie_estimator/dependencies/persistence_dependencies.py) (re-exported via [`dependencies/__init__.py`](../backend/src/aie_estimator/dependencies/__init__.py)) resolve repositories from application state.
- **Repositories**: [`JobsRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/jobs.py), [`MappingsRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/mappings.py), [`QuarantinedRecordsRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/quarantine.py), and [`VectorStoreRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) execute `psycopg.sql` queries returning frozen Pydantic models (`Job`, `Mapping`, `QuarantinedRecord`, `Document`, `ChunkBaseModel`, `ChunkInsert`, `ChunkMatch`). `VectorStoreRepository` exposes `find_document_id`, single-transaction atomic `persist_document_with_chunks` (raising `DuplicateDocumentError` on `source_path` conflicts), `search_by_cosine_distance` (`<=>`), and single-CTE RRF `search_hybrid`.
- **Versioned SQL Deltas**: [`migrate.py`](../backend/src/aie_estimator/foundation/persistence/migrate.py) runs ordered `.sql` scripts from [`foundation/persistence/migrations/`](../backend/src/aie_estimator/foundation/persistence/migrations/__init__.py) tracked in `schema_migrations` ([`0001_initial_schema.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0001_initial_schema.sql), [`0002_quarantine_and_validation_report.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0002_quarantine_and_validation_report.sql), [`0003_pgvector_documents_and_chunks.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0003_pgvector_documents_and_chunks.sql), [`0004_chunks_hnsw_halfvec_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0004_chunks_hnsw_halfvec_index.sql), [`0005_documents_metadata_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0005_documents_metadata_gin_index.sql), [`0006_chunks_content_fts_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0006_chunks_content_fts_gin_index.sql)). Migration `0003` activates `CREATE EXTENSION IF NOT EXISTS vector` and defines `public.documents` and `public.chunks` (`embedding vector(1536)` nullable, `ON DELETE CASCADE`) with 4 relational/JSONB indexes (`UNIQUE` `ix_documents_source_path`, `ix_chunks_document_id`, `ix_chunks_chunk_type`, `ix_chunks_metadata_gin` using `GIN`). Migration `0004` adds the concurrent full HNSW expression index `ix_chunks_embedding_hnsw_halfvec_cosine` over `(embedding::halfvec(1536))` (`halfvec_cosine_ops`, `m = 16`, `ef_construction = 200`) without a `WHERE` predicate, halving HNSW memory while keeping full-precision `vector(1536)` storage (`pgvector` HNSW skips `NULL` rows natively, and omitting `WHERE` avoids planner mismatches). Migration `0005` adds the concurrent GIN index `ix_documents_metadata_gin` on `public.documents (metadata)` to accelerate document-level `@>` containment filters. Migration `0006` adds the concurrent GIN expression index `ix_chunks_content_fts_gin` over `to_tsvector('english', content)` for English stemmed full-text search (normalizing inflections like `authentication`/`authenticating` -> `'authent'`, stripping stop words, and preserving technical acronyms like `FHIR`, `PSD2`, `JWT`, `SCADA`). Note: `CREATE EXTENSION IF NOT EXISTS vector` requires database `CREATE` privilege (or DBA pre-installation on restricted production roles).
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
matches = await VectorStoreRepository(pool).search_by_cosine_distance(
    query_vector,
    k=5,
    filters=SearchFilters(client_sector="finance", year_min=2023),
    iterative_scan="strict_order",
)
hybrid_matches = await VectorStoreRepository(pool).search_hybrid(
    "HL7 FHIR R4",
    query_vector,
    k=5,
    filters=SearchFilters(client_sector="healthcare"),
    iterative_scan="strict_order",
)
```

---

## Technical Considerations

1. **Windows `SelectorEventLoop` Compatibility**: `psycopg` 3 async connections reject Python 3.14's default `ProactorEventLoop` on Windows. Dev Uvicorn `--reload` already uses `SelectorEventLoop`; [`__main__.py`](../backend/src/aie_estimator/__main__.py) configures `loop="asyncio:SelectorEventLoop"` for non-reload Windows runs, and [`conftest.py`](../backend/tests/conftest.py) configures `anyio_backend` and `TestClient` `backend_options` with `loop_factory=asyncio.SelectorEventLoop` without deprecated event-loop policies.
2. **Wheel-Safe SQL Packaging**: [`migrate.py`](../backend/src/aie_estimator/foundation/persistence/migrate.py) loads `.sql` files via `importlib.resources.files("aie_estimator.foundation.persistence.migrations")` so migrations resolve inside [`../backend/Dockerfile`](../backend/Dockerfile)'s non-editable `uv_build` wheel. Migration scripts use pure PostgreSQL SQL without `psql` meta-commands (`\connect`).
3. **Zero DDL in Lifespan**: Schema migrations run explicitly via CLI rather than inside `Server.lifespan`, preventing multi-worker DDL lock contention and keeping app startup deterministic.
4. **Concurrency & Secret Hygiene**: `MappingsRepository.lookup_or_create` uses `INSERT ... ON CONFLICT (entity_type, original_hash) DO NOTHING RETURNING` with a `SELECT` fallback and atomic `source_names text[]` provenance appending to remain deterministic under parallel writers; neither pool startup nor repositories log `postgres_password` or plaintext PII.
5. **Bounded `pgvector` Codec Registration**: [`open_pool`](../backend/src/aie_estimator/foundation/persistence/database.py) passes `configure=register_vector_async` directly without a fallback wrapper and passes `timeout=DEFAULT_POOL_TIMEOUT_SECONDS` (10s) to `pool.open(wait=True, ...)`. Migrations must apply [`0003_pgvector_documents_and_chunks.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0003_pgvector_documents_and_chunks.sql) before starting the application; otherwise `psycopg_pool` logs `vector type not found in the database` warnings during retry and `open_pool` closes the pool and raises `ConnectionError` after the 10s timeout. Because `pgvector` registers `psycopg` adapters for `pgvector.Vector`, `pgvector.HalfVector`, and `numpy.ndarray` rather than plain `list[float]`, [`VectorStoreRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) wraps chunk writes in `pgvector.Vector(...)`, wraps search queries in `pgvector.HalfVector(...)`, and enforces `EMBEDDING_DIMENSIONS = 1536` before acquiring a connection.
6. **Atomic Vector Persistence, Cosine Search & Single-CTE Hybrid RRF**: `VectorStoreRepository.persist_document_with_chunks` uses `INSERT ... ON CONFLICT (source_path) DO NOTHING RETURNING id` plus a same-transaction `SELECT` fallback (raising `DuplicateDocumentError`) so expected duplicates never abort the PostgreSQL transaction block, and batches chunks with `executemany` so any failure rolls back the `documents` row cleanly. Both `search_by_cosine_distance` and `search_hybrid` share `_build_filter_predicates` (named `%(...)s` dictionary bindings for typed column equality, GIN-indexed `d.metadata @> %(doc_contains)s` via `Jsonb(...)`, and a single `jsonb_typeof(d.metadata -> 'year') = 'number'` guard for year bounds) and execute inside `conn.transaction()` over `public.chunks c INNER JOIN public.documents d ON d.id = c.document_id`. `search_by_cosine_distance` evaluates `(c.embedding::halfvec(1536)) <=> %(query_halfvec)s` with `pgvector.HalfVector(query_vector)` to match `ix_chunks_embedding_hnsw_halfvec_cosine`, while `search_hybrid` combines a `vector_candidates` leg (`c.embedding IS NOT NULL`) and an `fts_candidates` leg (`plainto_tsquery('english', %(query_text)s)` against `to_tsvector('english', c.content)`) using `FULL OUTER JOIN` and RRF (`_RRF_K = 60`, candidate pool `max(k * 4, 20)`), returning `ChunkMatch` with nullable `distance` (for FTS-only matches) and `score`. When filters are active and `HNSW_ITERATIVE_SCAN` (`Settings.hnsw_iterative_scan`, default `"strict_order"`) is `"strict_order"` or `"relaxed_order"`, allowlisted `SET LOCAL hnsw.iterative_scan` executes before the query so pooled connections never retain the setting. Logs (`vector_document_persisted`, `vector_document_duplicate`, `vector_chunks_searched`) emit scalar summary fields (`mode`, `k`, `results_count`, `has_filters`, `filter_count`, `iterative_scan`) and omit raw query text, raw vectors, filter values, and chunk text.
7. **Non-Transactional DDL & `INVALID` Index Recovery**: Scripts declaring `-- migrate: no-transaction` (such as [`0004_chunks_hnsw_halfvec_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0004_chunks_hnsw_halfvec_index.sql), [`0005_documents_metadata_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0005_documents_metadata_gin_index.sql), and [`0006_chunks_content_fts_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0006_chunks_content_fts_gin_index.sql)) cause [`migrate.py`](../backend/src/aie_estimator/foundation/persistence/migrate.py) to toggle `conn.autocommit = True` inside `try ... finally: conn.autocommit = False` before inserting into `public.schema_migrations`. Such scripts must remain strictly single-statement because PostgreSQL wraps multi-statement strings sent in one `execute()` call inside an implicit transaction block, which rejects `CREATE INDEX CONCURRENTLY`. If a concurrent index build aborts mid-flight, the migration is not recorded in `schema_migrations`, but PostgreSQL may leave an `INVALID` index (`pg_index.indisvalid = false`) that causes `IF NOT EXISTS` on a retry to skip rebuilding; inspect `SELECT indexrelid::regclass, indisvalid FROM pg_index WHERE NOT indisvalid;` and drop the invalid index concurrently before re-running `migrate`.
