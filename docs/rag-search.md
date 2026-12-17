# RAG Semantic & Hybrid Search

## Overview

`POST /api/v1/search` exposes filtered semantic and hybrid full-text retrieval over persisted PostgreSQL + `pgvector` chunks, with optional second-stage cross-encoder reranking. [`search_router`](../backend/src/aie_estimator/api/search_router.py) validates optional `mode` (`"vector"` default or `"hybrid"`), optional `rerank` / `distance_threshold` / `max_chunks_per_budget` overrides, and [`SearchFilters`](../backend/src/aie_estimator/schemas/search.py) (`SearchRequest.filters`), then delegates via [`execute_search`](../backend/src/aie_estimator/api/rag/search_execution.py) to [`SemanticRetriever`](../backend/src/aie_estimator/generation/rag/retriever.py) (wired via [`get_semantic_retriever`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) and [`get_reranker`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) with [`Settings`](../backend/src/aie_estimator/settings.py) defaults `hnsw_iterative_scan`, `hnsw_ef_search`, `retrieval_distance_threshold`, `retrieval_max_chunks_per_budget`, `retrieval_recall_top_k`, `retrieval_rrf_k`, `reranker_enabled`, and `reranker_model`, re-exported in [`dependencies`](../backend/src/aie_estimator/dependencies/__init__.py)). `SemanticRetriever` embeds the query with [`OpenAIEmbedder.embed_one`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py), dispatches to [`VectorStoreRepository.search_by_cosine_distance`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) (`mode="vector"`) or [`VectorStoreRepository.search_hybrid`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) (`mode="hybrid"`), optionally scores the recalled pool with [`CrossEncoderReranker`](../backend/src/aie_estimator/generation/rag/reranker.py) via `asyncio.to_thread`, applies soft-cap per-budget selection, and returns parent-document provenance plus latency (`embedding_time_ms`, `db_time_ms`, `rerank_time_ms`, `search_time_ms`) and `low_confidence` diagnostics. For multi-capability retrieval in [RAG Grounded Generation](rag-grounded-generation.md), `SemanticRetriever.search_by_queries` delegates single-query lists to `search()`, batches multiple queries through one `embed_many` call, merges and deduplicates hits by `chunk_id` (keeping best rank), optionally reranks up to `retrieval_recall_top_k` pooled hits in one pass against `" | ".join(queries)`, and applies `max_chunks_per_budget` once across the combined candidate list. Request and response contracts (`SearchMode`, `SearchRequest`, `SearchFilters`, `SearchResult`, `SearchResponse`) live in [`search.py`](../backend/src/aie_estimator/schemas/search.py).

---

## Usage Examples

### Request (`POST /api/v1/search`)

```json
{
  "query": "HL7 FHIR R4 patient mapping",
  "k": 5,
  "mode": "hybrid",
  "rerank": true,
  "distance_threshold": 0.6,
  "max_chunks_per_budget": 2,
  "filters": {
    "client_sectors": ["healthcare"],
    "chunk_types": ["budget_component"],
    "complexity": "high",
    "country": "ES",
    "main_technology": "Python",
    "year_min": 2023
  }
}
```

Configuration combinations (`A`/`B`/`C`/`D`) without code changes:

- **A (Vector)** / **B (Hybrid)**: `RERANKER_ENABLED=false` (or `"rerank": false`) with `"mode": "vector"` or `"mode": "hybrid"`.
- **C (Vector+Rerank)** / **D (Hybrid+Rerank)**: `RERANKER_ENABLED=true` (or `"rerank": true`) with `"mode": "vector"` or `"mode": "hybrid"`.

### Response (`200 OK`)

```json
{
  "query": "HL7 FHIR R4 patient mapping",
  "k": 5,
  "mode": "hybrid",
  "search_time_ms": 142,
  "embedding_time_ms": 62,
  "db_time_ms": 32,
  "reranked": true,
  "rerank_time_ms": 48,
  "low_confidence": false,
  "results": [
    {
      "chunk_id": 156,
      "document_id": 12,
      "chunk_type": "budget_component",
      "content": "HL7 FHIR R4 patient and encounter adapter...",
      "distance": 0.284,
      "score": 0.032002,
      "rerank_score": 5.412,
      "metadata": {
        "chunk_id": "BUD-2024-004::FHIR-001",
        "token_count": 48,
        "strategy": "structural",
        "complexity": "high"
      },
      "source_path": "budgets/bud-2024-004.json",
      "document_metadata": {
        "budget_id": "BUD-2024-004",
        "country": "ES",
        "total_estimated_hours": 420
      }
    }
  ]
}
```

### Verification CLIs

Baseline semantic verification ([`query_examples.py`](../backend/scripts/query_examples.py)):

```bash
uv --directory backend run python scripts/query_examples.py --ingest --output output_examples_s08.txt
```

See [`backend/output_examples_s08.txt`](../backend/output_examples_s08.txt) for the captured baseline output.

Side-by-side `"vector"` vs. `"hybrid"` comparison ([`eval_hybrid_search.py`](../backend/scripts/eval_hybrid_search.py)) across exact technical acronyms/identifiers and semantic paraphrases:

```bash
uv --directory backend run python scripts/eval_hybrid_search.py --k 5
```

Pre-flight cross-encoder reranker sanity check ([`verify_reranker_s10.py`](../backend/scripts/verify_reranker_s10.py), exits `0` when relevant outscores irrelevant, `1` on load/score error, `2` on ranking failure):

```bash
uv --directory backend run python scripts/verify_reranker_s10.py
```

In-process A/B/C/D retrieval and cross-encoder reranking benchmark ([`eval_reranking_s10.py`](../backend/scripts/eval_reranking_s10.py)) over the 5-query golden set ([`golden_retrieval_s10.json`](../backend/data/samples/golden_retrieval_s10.json)):

```bash
uv --directory backend run python scripts/eval_reranking_s10.py
```

---

## Technical Considerations

1. **Embedding-Space Alignment**: `SemanticRetriever` uses `OpenAIEmbedder.embed_one` (`text-embedding-3-small`, `1536` dimensions) so query vectors live in the exact same vector space as ingested chunks.
2. **HNSW `halfvec(1536)` Cosine Indexing, `HNSW_EF_SEARCH` & Filtered Iterative Scan**: [`0004_chunks_hnsw_halfvec_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0004_chunks_hnsw_halfvec_index.sql) creates `ix_chunks_embedding_hnsw_halfvec_cosine` over `(embedding::halfvec(1536))` (`halfvec_cosine_ops`, `m = 16`, `ef_construction = 200`), and [`0005_documents_metadata_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0005_documents_metadata_gin_index.sql) adds `ix_documents_metadata_gin` on `public.documents.metadata`. Both `search_by_cosine_distance` and `search_hybrid` execute a single SQL search query inside `conn.transaction()` against `public.chunks c INNER JOIN public.documents d`, binding `pgvector.HalfVector(query_vector)` and shared parameterized filters (`c.chunk_type = ANY(...)`, `d.document_type`, `(d.metadata ->> 'client_sector') = ANY(...)`, GIN-backed `d.metadata @>` for `main_technology`/`country`, GIN-backed `c.metadata @>` for `complexity`, and a single `jsonb_typeof(d.metadata -> 'year') = 'number'` guard for year bounds). Each search runs a single parameterized `SELECT set_config('hnsw.ef_search', %(ef_search)s, true), set_config('hnsw.iterative_scan', %(iterative_scan)s, true);` statement, applying `HNSW_EF_SEARCH` (`Settings.hnsw_ef_search`, default `40`, `1..1000`) and effective `hnsw.iterative_scan` (`Settings.hnsw_iterative_scan`, default `"strict_order"` when filters are active, `"off"` otherwise) without leaking GUCs across pooled connections.
3. **Cosine-Distance Threshold & Strict Soft-Fail**: `Settings.retrieval_distance_threshold` (`RETRIEVAL_DISTANCE_THRESHOLD`, default `0.6`, overridable per request via `SearchRequest.distance_threshold` in `[0.0, 2.0]`) is pushed into SQL `WHERE` via `(c.embedding::halfvec(1536)) <=> %(query_halfvec)s <= %(distance_threshold)s` while keeping `ORDER BY` aligned with the HNSW index. In `"hybrid"` mode, the cutoff applies only to `vector_candidates_cte` so lexical-only full-text hits (`distance=None`) survive. When no candidates qualify, `POST /api/v1/search` returns `200 OK` with `results: []` and `low_confidence: true` without relaxing the threshold or filters.
4. **Per-Budget Soft-Cap Diversity & Parent Provenance**: `Settings.retrieval_max_chunks_per_budget` (`RETRIEVAL_MAX_CHUNKS_PER_BUDGET`, default `2`, overridable per request via `SearchRequest.max_chunks_per_budget` in `[1, 50]`) caps chunks per `document_id` during pass 1 over an over-fetched candidate pool (`max(k * 4, 20)` when `max_chunks_per_budget < k`), then backfills remaining slots up to `k` evenly across document overflow queues in round-robin passes so small corpora are not artificially starved. Both repository queries project `d.source_path` and `d.metadata AS document_metadata` directly from the existing `INNER JOIN` onto `ChunkMatch` and `SearchResult` with zero extra round-trips.
5. **English Full-Text Indexing (`'english'` config) & `plainto_tsquery`**: [`0006_chunks_content_fts_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0006_chunks_content_fts_gin_index.sql) creates the concurrent expression index `ix_chunks_content_fts_gin` using `gin (to_tsvector('english', content))`. PostgreSQL's `'english'` configuration applies Snowball stemming so grammatical variants collapse to shared roots (`authentication` and `authenticating` -> `'authent'`; `reservations` and `reservation` -> `'reserv'`), strips high-frequency stop words (`for`, `with`, `and`) so missing glue words do not break matches, and preserves technical acronyms and identifiers in lowercase (`FHIR`, `PSD2`, `JWT`, `SCADA`, plus hyphenated codes like `AUTH-001` as both `'auth-001'` and its parts). `search_hybrid` repeats the exact `to_tsvector('english', c.content)` expression so PostgreSQL selects `ix_chunks_content_fts_gin` instead of falling back to a sequential scan, and parses user queries with `plainto_tsquery('english', %(query_text)s)` rather than `websearch_to_tsquery` so plain-language inputs containing punctuation or `-` never trigger operator syntax or accidental negation.
6. **Reciprocal Rank Fusion (RRF)**: Pure cosine distance (`[0, 2]`, lower is better) and PostgreSQL `ts_rank_cd` (unbounded `[0, inf)`, higher is better and sensitive to chunk length) operate on incompatible scales, making weighted linear score blending brittle when full-text returns `0` or `1` rows. `search_hybrid` executes a single PostgreSQL CTE combining two ranked candidate legs (`vector_candidates_cte` with `c.embedding IS NOT NULL` and `fts_candidates_cte` ranked by `ts_rank_cd` descending) via `FULL OUTER JOIN` and RRF scoring: `score = COALESCE(1.0 / (rrf_k + vec_rank), 0.0) + COALESCE(1.0 / (rrf_k + fts_rank), 0.0)`. The smoothing constant `RETRIEVAL_RRF_K` (`Settings.retrieval_rrf_k`, default `60`, `1..1000`) prevents a #1 spike in a single leg (`1/61 = 0.01639`) from beating a chunk ranked consistently well in both legs (e.g., #3 vector + #2 FTS = `0.03200`). Both CTE legs fetch `max(k * 4, 20)` candidates so exact-term matches outside the top-`k` vector results still overlap and fuse into the final top-`k`, ordered by `score DESC, v.distance ASC NULLS LAST, id ASC`.
7. **`distance` vs. `score` vs. `rerank_score` Semantics & Graceful Fallback**:
   - In `"vector"` mode, results are ordered by ascending cosine `distance` (`float`), and `score` is always `None`.
   - In `"hybrid"` mode, results are ordered by descending RRF `score` (`float`); `distance` is populated when the chunk appeared in `vector_candidates_cte` and `None` when the chunk entered solely via `fts_candidates_cte` (outside the vector candidate pool, above `distance_threshold`, or with `embedding IS NULL`).
   - When `plainto_tsquery` matches zero chunks (such as a pure semantic paraphrase or stop-word-only query), `fts_candidates_cte` is empty and `FULL OUTER JOIN` returns `vector_candidates_cte` in exact cosine rank order (`score = 1 / (rrf_k + vec_rank)`).
   - When cross-encoder reranking executes, `reranked` is `True`, `rerank_time_ms` records cross-encoder scoring latency separately from `db_time_ms`, and each `SearchResult` carries `rerank_score` alongside its original `distance` and `score`.
8. **Cross-Encoder Recall-then-Rerank & Lazy Singleton Lifecycle**: `get_reranker` caches [`CrossEncoderReranker`](../backend/src/aie_estimator/generation/rag/reranker.py) on `request.app.state.reranker` keyed by `Settings.reranker_model` (`RERANKER_MODEL`, default `"cross-encoder/ms-marco-MiniLM-L-6-v2"`), deferring `sentence_transformers` import and model weight loading under a `threading.Lock` until the first non-empty `score()` call. When reranking is active (`SearchRequest.rerank` or `Settings.reranker_enabled` when `rerank` is `None`), `SemanticRetriever` recalls `max(retrieval_recall_top_k, k * 4, 20)` candidates (`RETRIEVAL_RECALL_TOP_K`, default `50`, `1..200`) under `distance_threshold`, short-circuits on zero hits (`reranked: false`, `rerank_time_ms: 0`), offloads scoring via `asyncio.to_thread`, sorts by descending `rerank_score` (preserving recall rank on ties), and applies `_select_diverse_matches` afterward. In `search_by_queries`, deduplicated candidates are capped to `retrieval_recall_top_k` and scored in one batched pass against `" | ".join(queries)`.
9. **Strict Filter Validation & Empty Corpus Behavior**: `SearchRequest` defaults `mode` to `"vector"` and `rerank` to `None`, rejects unsupported modes (such as `"keyword"`) or non-boolean `rerank` values with HTTP `422`, and enforces `extra="forbid"`, `str_strip_whitespace=True`, closed `Sector` / `Complexity` literals, non-empty `client_sectors` / `chunk_types` lists (with non-blank entries), and `year_min <= year_max` before any embedding or database call; omitting any `SearchFilters` field or passing `null` matches all values for that field (while empty lists `[]` are rejected with HTTP `422`), and empty `filters: {}` behaves identically to `filters: null`. When `public.chunks` has zero matching rows (or only `NULL` embeddings in `"vector"` mode), `POST /api/v1/search` returns `200 OK` with `results: []`, `low_confidence: true`, `reranked: false`, and `rerank_time_ms: 0`.
10. **Sanitized Error Mapping & PII Hygiene**: Unconfigured `db_pool` (`ConnectionError`), `embedder is None` or `rerank=True` with `reranker is None` (`RetrieverUnavailableError`), `RateLimitError`, and `psycopg.Error` map to HTTP `503`; upstream `APIError` maps to `502`; unexpected failures map to `500`. `rag.search` spans (`search.mode`, `search.rerank`, `search.ef_search`, `search.iterative_scan`, `search.embedding_time_ms`, `search.db_time_ms`, `search.rerank_time_ms`, `search.low_confidence`, etc.) and `search_query_*` / `vector_chunks_searched` / `reranker_*` logs record scalar metadata (`mode`, `rerank`, `query_length`, `k`, `has_filters`, `filter_count`, sorted `filter_fields`, `iterative_scan`, `ef_search`, `distance_threshold`, latency breakdown, `low_confidence`, `model`, `pairs`), never logging raw query text, raw vectors, filter values, or chunk content.
