# RAG Semantic Search

## Overview

`POST /api/v1/search` exposes filtered semantic k-nearest-neighbor retrieval over persisted PostgreSQL + `pgvector` chunks. [`search_router`](../backend/src/aie_estimator/api/search_router.py) validates optional [`SearchFilters`](../backend/src/aie_estimator/schemas/search.py) (`SearchRequest.filters`) and delegates to [`SemanticRetriever`](../backend/src/aie_estimator/generation/rag/retriever.py) (wired via [`get_semantic_retriever`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) with [`Settings.hnsw_iterative_scan`](../backend/src/aie_estimator/settings.py) and re-exported in [`dependencies`](../backend/src/aie_estimator/dependencies/__init__.py)), which embeds the query with [`OpenAIEmbedder.embed_one`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py) and ranks matching chunks via [`VectorStoreRepository.search_by_cosine_distance`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py). Request and response contracts (`SearchRequest`, `SearchFilters`, `SearchResult`, `SearchResponse`) live in [`search.py`](../backend/src/aie_estimator/schemas/search.py).

---

## Usage Examples

### Request (`POST /api/v1/search`)

```json
{
  "query": "REST API with OAuth authentication for fintech sector",
  "k": 5,
  "filters": {
    "client_sector": "finance",
    "main_technology": "Python",
    "year_min": 2023
  }
}
```

### Response (`200 OK`)

```json
{
  "query": "REST API with OAuth authentication for fintech sector",
  "k": 5,
  "search_time_ms": 87,
  "results": [
    {
      "chunk_id": 156,
      "document_id": 12,
      "chunk_type": "budget_component",
      "content": "OAuth 2.0 authentication backend...",
      "distance": 0.231,
      "metadata": {
        "chunk_id": "BUD-2024-001::AUTH-001",
        "token_count": 48,
        "strategy": "structural"
      }
    }
  ]
}
```

### Verification CLI ([`query_examples.py`](../backend/scripts/query_examples.py))

Seed the 17-budget sample corpus idempotently (`409 Conflict` skipped) and run all five representative query categories against a running backend:

```bash
uv --directory backend run python scripts/query_examples.py --ingest --output output_examples_s08.txt
```

See [`backend/output_examples_s08.txt`](../backend/output_examples_s08.txt) for the captured Session 8 live sequential-scan baseline.

---

## Technical Considerations

1. **Embedding-Space Alignment**: `SemanticRetriever` uses `OpenAIEmbedder.embed_one` (`text-embedding-3-small`, `1536` dimensions) so query vectors live in the exact same vector space as ingested chunks.
2. **HNSW `halfvec(1536)` Cosine Indexing & Filtered Iterative Scan**: [`0004_chunks_hnsw_halfvec_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0004_chunks_hnsw_halfvec_index.sql) creates `ix_chunks_embedding_hnsw_halfvec_cosine` over `(embedding::halfvec(1536))` (`halfvec_cosine_ops`, `m = 16`, `ef_construction = 200`), and [`0005_documents_metadata_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0005_documents_metadata_gin_index.sql) adds `ix_documents_metadata_gin` on `public.documents.metadata`. `VectorStoreRepository.search_by_cosine_distance` executes inside `conn.transaction()` against `public.chunks c INNER JOIN public.documents d`, binding `pgvector.HalfVector(query_vector)` with `c.embedding IS NOT NULL`, typed-column equality (`c.chunk_type`, `d.document_type`), GIN-backed `d.metadata @>` containment, a single `jsonb_typeof(d.metadata -> 'year') = 'number'` guard for year range bounds, and `ORDER BY (c.embedding::halfvec(1536)) <=> %s ASC LIMIT %s`. When filters are active and `HNSW_ITERATIVE_SCAN` (`Settings.hnsw_iterative_scan`, default `"strict_order"`) is not `"off"`, it issues allowlisted `SET LOCAL hnsw.iterative_scan` before the search query to prevent HNSW candidate starvation without leaking settings across pooled connections.
3. **Strict Filter Validation & Empty Corpus Behavior**: `SearchFilters` exposes six core filters (`document_type`, `chunk_type`, `client_sector`, `main_technology`, `year_min`, `year_max`; set `year_min == year_max` for an exact year) and enforces `extra="forbid"`, `str_strip_whitespace=True`, the closed `Sector` literal, and `year_min <= year_max` with HTTP `422` before embedding or DB calls; empty `filters: {}` behaves identically to `filters: null`. When `public.chunks` has zero matching rows or only `NULL` embeddings, `POST /api/v1/search` returns `200 OK` with `results: []`.
4. **Sanitized Error Mapping & PII Hygiene**: Unconfigured `db_pool` (`ConnectionError`), `embedder is None` (`RetrieverUnavailableError`), `RateLimitError`, and `psycopg.Error` map to HTTP `503`; upstream `APIError` maps to `502`; unexpected failures map to `500`. `rag.search` spans (reading `SemanticRetriever.iterative_scan` directly) and `search_query_*` / `vector_chunks_searched` logs record `query_length`, `k`, `has_filters`, `filter_count`, sorted `filter_fields`, and `iterative_scan`, never logging raw query text, raw vectors, filter values, or chunk content.
