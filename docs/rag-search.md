# RAG Semantic Search

## Overview

`POST /api/v1/search` exposes semantic k-nearest-neighbor retrieval over persisted PostgreSQL + `pgvector` chunks. [`search_router`](../backend/src/aie_estimator/api/search_router.py) delegates to [`SemanticRetriever`](../backend/src/aie_estimator/generation/rag/retriever.py) (wired via [`get_semantic_retriever`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) and re-exported in [`dependencies`](../backend/src/aie_estimator/dependencies/__init__.py)), which embeds the incoming query with [`OpenAIEmbedder.embed_one`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py) and ranks chunks via [`VectorStoreRepository.search_by_cosine_distance`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py). Request and response contracts (`SearchRequest`, `SearchResult`, `SearchResponse`) live in [`search.py`](../backend/src/aie_estimator/schemas/search.py).

---

## Usage Examples

### Request (`POST /api/v1/search`)

```json
{
  "query": "REST API with OAuth authentication for fintech sector",
  "k": 5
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
2. **HNSW `halfvec(1536)` Cosine Indexing**: [`0004_chunks_hnsw_halfvec_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0004_chunks_hnsw_halfvec_index.sql) creates a full concurrent HNSW expression index (`ix_chunks_embedding_hnsw_halfvec_cosine`, `halfvec_cosine_ops`, `m = 16`, `ef_construction = 200`) over `(embedding::halfvec(1536))` while preserving full-precision `vector(1536)` column storage. `VectorStoreRepository.search_by_cosine_distance` executes a single-key `ORDER BY (embedding::halfvec(1536)) <=> %s ASC LIMIT %s` query binding `pgvector.HalfVector(query_vector)` with `WHERE embedding IS NOT NULL` to match the expression index (float16 quantization introduces negligible `~1e-4` distance rounding while halving HNSW graph memory).
3. **Empty Corpus Behavior**: When `public.chunks` has zero rows or only `NULL` embeddings, `POST /api/v1/search` returns `200 OK` with `results: []`.
4. **Sanitized Error Mapping & PII Hygiene**: Unconfigured `db_pool` (`ConnectionError`), `embedder is None` (`RetrieverUnavailableError`), `RateLimitError`, and `psycopg.Error` map to HTTP `503`; upstream `APIError` maps to `502`; unexpected failures map to `500`. `rag.search` spans and `search_query_*` logs record `query_length` and `k`, never raw query text, raw vectors, or chunk content.
