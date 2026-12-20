# RAG Semantic & Hybrid Search

## Overview

`POST /api/v1/search` exposes filtered semantic and hybrid full-text retrieval over persisted PostgreSQL + `pgvector` chunks, following a 6-stage cheap-to-expensive-to-soft pipeline: `[1] transform + route` -> `[2] SQL hard filters` -> `[3] vector/hybrid + fusion` -> `[4] cross-encoder rerank` -> `[5] score normalization + soft temporal decay` -> `[6] per-document diversity cap + top-k`. For authenticated and rate-limited callers, [`retrieval_router`](../backend/src/aie_estimator/api/retrieval_router.py) exposes the same retrieval pipeline at `POST /api/v1/retrieval/search` behind `RETRIEVAL_API_KEY` (see [RAG API Security & Isolation](rag-api-security.md)). [`search_router`](../backend/src/aie_estimator/api/search_router.py) validates optional `mode` (`"vector"` default or `"hybrid"`), optional `rerank` / `transform` / `routing` / `temporal_decay` / `distance_threshold` / `max_chunks_per_document` overrides, and [`SearchFilters`](../backend/src/aie_estimator/schemas/search.py) (`SearchRequest.filters`, including `document_types` and `tech_stack`), then delegates via [`execute_search`](../backend/src/aie_estimator/api/rag/search_execution.py) to [`QueryRouter`](../backend/src/aie_estimator/generation/rag/router.py) (wired via [`get_query_router`](../backend/src/aie_estimator/dependencies/rag_dependencies.py)), [`QueryTransformer`](../backend/src/aie_estimator/generation/rag/query_transform.py) (wired via [`get_query_transformer`](../backend/src/aie_estimator/dependencies/rag_dependencies.py)), and [`SemanticRetriever`](../backend/src/aie_estimator/generation/rag/retriever.py) (wired via [`get_semantic_retriever`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) and [`get_reranker`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) with [`Settings`](../backend/src/aie_estimator/settings.py) defaults `routing_enabled`, `router_model`, `router_max_tokens`, `query_transform_enabled`, `query_transform_model`, `query_transform_max_tokens`, `query_transform_max_subqueries`, `hnsw_iterative_scan`, `hnsw_ef_search`, `retrieval_distance_threshold`, `retrieval_max_chunks_per_document`, `retrieval_recall_top_k`, `retrieval_rrf_k`, `reranker_enabled`, `reranker_model`, `temporal_decay_enabled`, and `temporal_decay_half_life_days`, re-exported in [`dependencies`](../backend/src/aie_estimator/dependencies/__init__.py)). When routing is enabled (via `request.routing` or `Settings.routing_enabled`), `QueryRouter` resolves targets in `{"historical_budget", "meeting_transcript", "technical_doc"}` (`DocumentType`) using [`render_query_routing_prompt`](../backend/src/aie_estimator/foundation/prompts/loader.py) at Level 2. When query transformation is active (`"expansion"` or `"decomposition"`), [`render_query_transform_prompt`](../backend/src/aie_estimator/foundation/prompts/loader.py) renders `query_transform/v1` templates and `SemanticRetriever.search_by_queries` batches sub-queries via `embed_many`, runs concurrent `asyncio.gather` repository lookups, fuses per-document-type lists with [`reciprocal_rank_fusion`](../backend/src/aie_estimator/generation/rag/fusion.py) (`fusion="rrf"`) or [`round_robin_merge`](../backend/src/aie_estimator/generation/rag/fusion.py) (`fusion="round_robin"`), and merges multi-type pools via `round_robin_merge`. `SemanticRetriever` dispatches to [`VectorStoreRepository.search_by_cosine_distance`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) (`mode="vector"`) or [`VectorStoreRepository.search_hybrid`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) (`mode="hybrid"`), optionally scores the recalled pool with [`CrossEncoderReranker`](../backend/src/aie_estimator/generation/rag/reranker.py) via `asyncio.to_thread`, applies optional recency decay via [`apply_temporal_decay`](../backend/src/aie_estimator/generation/rag/temporal.py), applies soft-cap per-document selection, and returns parent-document provenance (`document_type`, `source_path`, `document_metadata`), routing audit fields (`routing_level`, `document_types_searched`, `routing_reason`, `routing_time_ms`), latency breakdown (`transform_time_ms`, `embedding_time_ms`, `db_time_ms`, `rerank_time_ms`, `search_time_ms`), `transform_technique_used`, `sub_queries`, `temporal_decay_applied`, `filtered_candidates`, `final_score`, and `low_confidence` diagnostics. For multi-capability retrieval in [RAG Grounded Generation](rag-grounded-generation.md), `SemanticRetriever.search_by_queries` defaults to `fusion="round_robin"` and `rerank_query=None` (`" | ".join(queries)`). Request and response contracts (`RoutingLevel`, `SearchMode`, `TransformStrategy`, `FusionStrategy`, `SearchRequest`, `SearchFilters`, `SearchResult`, `SearchResponse`) live in [`search.py`](../backend/src/aie_estimator/schemas/search.py), while `DocumentType` and `DOCUMENT_TYPES` live in [`embeddings.py`](../backend/src/aie_estimator/schemas/embeddings.py).

---

## Usage Examples

### Request (`POST /api/v1/search`)

```json
{
  "query": "HL7 FHIR R4 patient mapping",
  "k": 5,
  "mode": "hybrid",
  "rerank": true,
  "transform": true,
  "routing": true,
  "temporal_decay": true,
  "distance_threshold": 0.6,
  "max_chunks_per_document": 2,
  "filters": {
    "document_types": ["historical_budget"],
    "client_sectors": ["healthcare"],
    "chunk_types": ["budget_component"],
    "complexity": "high",
    "country": "ES",
    "main_technology": "Python",
    "tech_stack": ["python", "fhir"],
    "year_min": 2023
  }
}
```

Configuration combinations (`A`/`B`/`C`/`D`) without code changes:

- **A (Vector)** / **B (Hybrid)**: `RERANKER_ENABLED=false` (or `"rerank": false`) with `"mode": "vector"` or `"mode": "hybrid"`.
- **C (Vector+Rerank)** / **D (Hybrid+Rerank)**: `RERANKER_ENABLED=true` (or `"rerank": true`) with `"mode": "vector"` or `"mode": "hybrid"`.
- **Query Transformation, Routing & Temporal Decay Toggles** (`QUERY_TRANSFORM_ENABLED=true`, `RERANKER_ENABLED=true`, `ROUTING_ENABLED=true`, and `TEMPORAL_DECAY_ENABLED=true` by default; `transform`, `rerank`, `routing`, and `temporal_decay` are overridable per request):
  ```env
  QUERY_TRANSFORM_ENABLED=true
  QUERY_TRANSFORM_MODEL=reasoner-fast
  QUERY_TRANSFORM_MAX_TOKENS=6000
  QUERY_TRANSFORM_MAX_SUBQUERIES=4
  RERANKER_ENABLED=true
  RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
  ROUTING_ENABLED=true
  ROUTER_MODEL=reasoner-fast
  ROUTER_MAX_TOKENS=6000
  TEMPORAL_DECAY_ENABLED=true
  TEMPORAL_DECAY_HALF_LIFE_DAYS=900
  ```

### Response (`200 OK`)

```json
{
  "query": "HL7 FHIR R4 patient mapping",
  "k": 5,
  "mode": "hybrid",
  "search_time_ms": 142,
  "routing_level": "explicit",
  "document_types_searched": ["historical_budget"],
  "routing_reason": "Caller specified document_types.",
  "routing_time_ms": 0,
  "transform_technique_used": "passthrough",
  "sub_queries": [],
  "transform_time_ms": 0,
  "embedding_time_ms": 62,
  "db_time_ms": 32,
  "reranked": true,
  "rerank_time_ms": 48,
  "temporal_decay_applied": true,
  "filtered_candidates": {"historical_budget": 14},
  "low_confidence": false,
  "results": [
    {
      "chunk_id": 156,
      "document_id": 12,
      "chunk_type": "budget_component",
      "content": "HL7 FHIR R4 patient and encounter adapter...",
      "document_type": "historical_budget",
      "distance": 0.284,
      "score": 0.032002,
      "rerank_score": 5.412,
      "final_score": 0.569,
      "metadata": {
        "chunk_id": "BUD-2024-004::FHIR-001",
        "token_count": 48,
        "complexity": "high"
      },
      "source_path": "budgets/bud-2024-004.json",
      "document_metadata": {
        "budget_id": "BUD-2024-004",
        "country": "ES",
        "total_estimated_hours": 420,
        "strategy": "structural"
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

In-process A/B/C/D retrieval and cross-encoder reranking benchmark ([`eval_reranking_s10.py`](../backend/scripts/eval_reranking_s10.py), pinning `document_type="historical_budget"`) over the 5-query golden set ([`golden_retrieval_s10.json`](../backend/data/samples/golden_retrieval_s10.json)):

```bash
uv --directory backend run python scripts/eval_reranking_s10.py
```

Idempotent multi-family seed CLI ([`ingest_multi_index_s10.py`](../backend/scripts/ingest_multi_index_s10.py)) loading transcripts (`5` docs, `11` chunks), technical docs (`4` docs, `8` chunks), and `task_corpus.json` budgets (`60` docs, `1,543` chunks):

```bash
uv --directory backend run python scripts/ingest_multi_index_s10.py
```

---

## Technical Considerations

1. **Embedding-Space Alignment**: `SemanticRetriever` uses `OpenAIEmbedder.embed_one` (`text-embedding-3-small`, `1536` dimensions) so query vectors live in the exact same vector space as ingested chunks.
2. **HNSW `halfvec(1536)` Cosine Indexing, `HNSW_EF_SEARCH`, `document_type` Index & Filtered Iterative Scan**: [`0004_chunks_hnsw_halfvec_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0004_chunks_hnsw_halfvec_index.sql) creates `ix_chunks_embedding_hnsw_halfvec_cosine` over `(embedding::halfvec(1536))` (`halfvec_cosine_ops`, `m = 16`, `ef_construction = 200`), [`0005_documents_metadata_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0005_documents_metadata_gin_index.sql) adds `ix_documents_metadata_gin` on `public.documents.metadata`, and [`0008_documents_document_type_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0008_documents_document_type_index.sql) adds the concurrent B-tree index `ix_documents_document_type` on `public.documents (document_type)`. Both `search_by_cosine_distance` and `search_hybrid` execute a single SQL search query inside `conn.transaction()` against `public.chunks c INNER JOIN public.documents d`, binding `pgvector.HalfVector(query_vector)` and shared parameterized filters (`c.chunk_type = ANY(...)`, `d.document_type = ANY(...)`, `(d.metadata ->> 'client_sector') = ANY(...)`, GIN-backed `d.metadata @>` for `main_technology`/`country`, GIN-backed `c.metadata @>` for `complexity`, `(c.metadata -> 'tech_stack') ?| %(tech_stack)s::text[]` guarded by `jsonb_typeof`, and family-aware `year_min`/`year_max` comparing integer `year` on `historical_budget`, ISO `meeting_date` on `meeting_transcript`, and passing undated `technical_doc` rows through), and projecting `d.source_path`, `d.document_type`, and `d.metadata AS document_metadata` onto `ChunkMatch`. When filters are active, both methods prepend a 1-row `filtered_count_cte` `LEFT JOIN`ed on `TRUE` to return `(matches, filtered_candidates)` in one database round-trip (`filtered_candidates=None` when unfiltered) and emit `empty_reason` (`"filters_matched_zero"` at `WARNING`, `"threshold_excluded_all"` at `INFO`, or `None`) on `vector_chunks_searched`. Each search runs a single parameterized `SELECT set_config('hnsw.ef_search', %(ef_search)s, true), set_config('hnsw.iterative_scan', %(iterative_scan)s, true);` statement, applying `HNSW_EF_SEARCH` (`Settings.hnsw_ef_search`, default `40`, `1..1000`) and effective `hnsw.iterative_scan` (`Settings.hnsw_iterative_scan`, default `"strict_order"` when filters are active, `"off"` otherwise) without leaking GUCs across pooled connections.
3. **Cosine-Distance Threshold & Strict Soft-Fail**: `Settings.retrieval_distance_threshold` (`RETRIEVAL_DISTANCE_THRESHOLD`, default `0.6`, overridable per request via `SearchRequest.distance_threshold` in `[0.0, 2.0]`) is pushed into SQL `WHERE` via `(c.embedding::halfvec(1536)) <=> %(query_halfvec)s <= %(distance_threshold)s` while keeping `ORDER BY` aligned with the HNSW index. In `"hybrid"` mode, the cutoff applies only to `vector_candidates_cte` so lexical-only full-text hits (`distance=None`) survive. When no candidates qualify, `POST /api/v1/search` returns `200 OK` with `results: []` and `low_confidence: true` without relaxing the threshold or filters.
4. **Per-Document Soft-Cap Diversity & Parent Provenance**: `Settings.retrieval_max_chunks_per_document` (`RETRIEVAL_MAX_CHUNKS_PER_DOCUMENT`, default `2`, overridable per request via `SearchRequest.max_chunks_per_document` in `[1, 50]`) caps chunks per `document_id` during pass 1 over an over-fetched candidate pool (`max(k * 4, 20)` when `max_chunks_per_document < k`), then backfills remaining slots up to `k` evenly across document overflow queues in round-robin passes so small corpora are not artificially starved. Both repository queries project `d.source_path`, `d.document_type`, and `d.metadata AS document_metadata` directly from the existing `INNER JOIN` onto `ChunkMatch` and `SearchResult` with zero extra round-trips.
5. **English Full-Text Indexing (`'english'` config) & `plainto_tsquery`**: [`0006_chunks_content_fts_gin_index.sql`](../backend/src/aie_estimator/foundation/persistence/migrations/0006_chunks_content_fts_gin_index.sql) creates the concurrent expression index `ix_chunks_content_fts_gin` using `gin (to_tsvector('english', content))`. PostgreSQL's `'english'` configuration applies Snowball stemming so grammatical variants collapse to shared roots (`authentication` and `authenticating` -> `'authent'`; `reservations` and `reservation` -> `'reserv'`), strips high-frequency stop words (`for`, `with`, `and`) so missing glue words do not break matches, and preserves technical acronyms and identifiers in lowercase (`FHIR`, `PSD2`, `JWT`, `SCADA`, plus hyphenated codes like `AUTH-001` as both `'auth-001'` and its parts). `search_hybrid` repeats the exact `to_tsvector('english', c.content)` expression so PostgreSQL selects `ix_chunks_content_fts_gin` instead of falling back to a sequential scan, and parses user queries with `plainto_tsquery('english', %(query_text)s)` rather than `websearch_to_tsquery` so plain-language inputs containing punctuation or `-` never trigger operator syntax or accidental negation.
6. **Reciprocal Rank Fusion (RRF)**: Pure cosine distance (`[0, 2]`, lower is better) and PostgreSQL `ts_rank_cd` (unbounded `[0, inf)`, higher is better and sensitive to chunk length) operate on incompatible scales, making weighted linear score blending brittle when full-text returns `0` or `1` rows. `search_hybrid` executes a single PostgreSQL CTE combining two ranked candidate legs (`vector_candidates_cte` with `c.embedding IS NOT NULL` and `fts_candidates_cte` ranked by `ts_rank_cd` descending) via `FULL OUTER JOIN` and RRF scoring: `score = COALESCE(1.0 / (rrf_k + vec_rank), 0.0) + COALESCE(1.0 / (rrf_k + fts_rank), 0.0)`. The smoothing constant `RETRIEVAL_RRF_K` (`Settings.retrieval_rrf_k`, default `60`, `1..1000`) prevents a #1 spike in a single leg (`1/61 = 0.01639`) from beating a chunk ranked consistently well in both legs (e.g., #3 vector + #2 FTS = `0.03200`). Both CTE legs fetch `max(k * 4, 20)` candidates so exact-term matches outside the top-`k` vector results still overlap and fuse into the final top-`k`, ordered by `score DESC, v.distance ASC NULLS LAST, id ASC`.
7. **`distance` vs. `score` vs. `rerank_score` Semantics & Graceful Fallback**:
   - In `"vector"` mode, results are ordered by ascending cosine `distance` (`float`), and `score` is always `None`.
   - In `"hybrid"` mode, results are ordered by descending RRF `score` (`float`); `distance` is populated when the chunk appeared in `vector_candidates_cte` and `None` when the chunk entered solely via `fts_candidates_cte` (outside the vector candidate pool, above `distance_threshold`, or with `embedding IS NULL`).
   - When `plainto_tsquery` matches zero chunks (such as a pure semantic paraphrase or stop-word-only query), `fts_candidates_cte` is empty and `FULL OUTER JOIN` returns `vector_candidates_cte` in exact cosine rank order (`score = 1 / (rrf_k + vec_rank)`).
   - When cross-encoder reranking executes, `reranked` is `True`, `rerank_time_ms` records cross-encoder scoring latency separately from `db_time_ms`, and each `SearchResult` carries `rerank_score` alongside its original `distance` and `score`.
8. **Cross-Encoder Recall-then-Rerank & Lazy Singleton Lifecycle**: `get_reranker` caches [`CrossEncoderReranker`](../backend/src/aie_estimator/generation/rag/reranker.py) on `request.app.state.reranker` keyed by `Settings.reranker_model` (`RERANKER_MODEL`, default `"cross-encoder/ms-marco-MiniLM-L-6-v2"`), deferring `sentence_transformers` import and model weight loading under a `threading.Lock` until the first non-empty `score()` call. When reranking is active (`SearchRequest.rerank` or `Settings.reranker_enabled` when `rerank` is `None`), `SemanticRetriever` recalls `max(retrieval_recall_top_k, k * 4, 20)` candidates (`RETRIEVAL_RECALL_TOP_K`, default `50`, `1..200`) under `distance_threshold`, short-circuits on zero hits (`reranked: false`, `rerank_time_ms: 0`), offloads scoring via `asyncio.to_thread`, sorts by descending `rerank_score` (preserving recall rank on ties), and applies `_select_diverse_matches` afterward. In `search_by_queries`, fused candidates (`fusion="rrf"` for `"expansion"` or `fusion="round_robin"` for `"decomposition"` and `RagEstimator`) are capped to `retrieval_recall_top_k` and scored in one batched pass against `rerank_query` (`request.query` in `execute_search`, or `" | ".join(queries)` when omitted).
9. **Strict Filter Validation & Empty Corpus Behavior**: `SearchRequest` defaults `mode` to `"vector"` and `rerank` / `transform` / `routing` / `temporal_decay` to `None`, rejects unsupported modes (such as `"keyword"`), removed fields (such as `max_chunks_per_budget`, top-level `collections`, `reference_date`, or singular `filters.document_type`), and non-boolean `rerank` / `transform` / `routing` / `temporal_decay` values (`StrictBool` on all four rejects `1`/`0`) with HTTP `422`, and enforces `extra="forbid"`, `str_strip_whitespace=True`, closed `Sector` / `Complexity` literals, non-empty `document_types` / `client_sectors` / `chunk_types` / `tech_stack` lists (with non-blank entries), and `year_min <= year_max` before any embedding or database call; omitting any `SearchFilters` field or passing `null` matches all values for that field (while empty lists `[]` are rejected with HTTP `422`), and empty `filters: {}` behaves identically to `filters: null`. When `public.chunks` has zero matching rows (or only `NULL` embeddings in `"vector"` mode), `POST /api/v1/search` returns `200 OK` with `results: []`, `low_confidence: true`, `reranked: false`, `rerank_time_ms: 0`, `temporal_decay_applied: false`, and `filtered_candidates` reporting `0` when filters matched nothing.
10. **Sanitized Error Mapping & PII Hygiene**: Unconfigured `db_pool` (`ConnectionError`), `embedder is None` or `rerank=True` with `reranker is None` (`RetrieverUnavailableError`), `RateLimitError`, and `psycopg.Error` map to HTTP `503`; upstream `APIError` maps to `502`; unexpected failures map to `500`. `rag.search` spans (`search.mode`, `search.rerank`, `search.transform`, `search.routing_enabled`, `search.temporal_decay`, `search.temporal_decay_applied`, `search.filtered_candidates_total`, `search.routing_level`, `search.document_types_searched`, `search.routing_time_ms`, `search.transform_technique`, `search.sub_query_count`, `search.transform_time_ms`, `search.fusion_strategy`, `search.ef_search`, `search.iterative_scan`, `search.embedding_time_ms`, `search.db_time_ms`, `search.rerank_time_ms`, `search.low_confidence`, etc.) and `search_query_*` / `query_routing_*` / `query_transform_*` / `vector_chunks_searched` / `reranker_*` logs record scalar metadata (`mode`, `rerank`, `transform`, `temporal_decay`, `temporal_decay_applied`, `filtered_candidates_total`, `filtered_candidates`, `empty_reason`, `routing_level`, `document_types_searched`, `routing_time_ms`, `transform_technique_used`, `sub_query_count`, `transform_time_ms`, `fusion_strategy`, `technique`, `level`, `document_types`, `query_length`, `k`, `has_filters`, `filter_count`, sorted `filter_fields`, `iterative_scan`, `ef_search`, `distance_threshold`, latency breakdown, `low_confidence`, `model`, `cost_usd`, `pairs`), never logging raw query text, sub-queries, `routing_reason`, raw vectors, filter values, or chunk content.
11. **Query Transformation, Deterministic Gating & Strategy-Aware Fusion**:
   - **Deterministic Gate (`choose_technique`)**: Queries `< 6` words stay `"passthrough"` at `0 ms` and `$0` LLM cost; queries with `>= 25` words, `>= 2` topic connectors (`" and "`, `","`, `";"`, `" plus "`, `" also "`), or `>= 2` sentences route to `"decomposition"`; all remaining queries (`6..24` words) route to `"expansion"`.
   - **Strategy-to-Fusion Dispatch & `AsyncConnectionPool` Bound**: `"expansion"` merges via `reciprocal_rank_fusion` (0-based `1 / (k + position)` consensus ordering without mutating `ChunkMatch.score`, keeping `SearchResult.score=None` in `"vector"` mode); `"decomposition"` merges via `round_robin_merge` so each sub-topic receives top-slot representation. Sub-queries are capped at `query_transform_max_subqueries <= 4` (`Settings` `le=4`, `_QueryTransformation` `max_length=4`, prompt `{{ max_subqueries }}`, and post-filter slicing) so concurrent `asyncio.gather` DB lookups (`<= 4` connections) stay safely inside `DEFAULT_MAX_POOL_SIZE = 10`.
   - **Fail-Open Degradation & Separation from `QueryReformulator`**: `get_query_transformer` returns `None` when no chat LLM key is configured (`execute_search` logs `query_transform_skipped` and executes standard single-query search), and `QueryTransformer.transform` catches `LLMProviderError`, `ValidationError`, or empty filtered sub-queries (`query_transform_fallback`), degrading to `"passthrough"` with `[query]`. Even when `"expansion"` or `"decomposition"` yields 1 sub-query (delegated via `search_by_queries` to `search()`), `execute_search` restores `SearchResponse.query` to `request.query` and folds `transform_time_ms` into `search_time_ms`. Heavyweight fail-closed transcript-to-`EstimationQuery` extraction remains isolated in [`QueryReformulator`](../backend/src/aie_estimator/generation/rag/query_reformulator.py).
12. **Cascading Multi-Document-Type Query Routing & Cross-Type Merging**:
   - **Unified Tables via `document_type` Discriminator**: Historical budgets (`"historical_budget"`), meeting transcripts (`"meeting_transcript"`), and technical docs (`"technical_doc"`) share `public.documents` and `public.chunks` (indexed by `ix_documents_document_type`) rather than separate per-family chunk tables or a wrapper collection abstraction, keeping global `chunk_id` uniqueness intact.
   - **4-Level Cascade (`router.py`)**: Level 0 (`"explicit"`) resolves `filters.document_types` (deduplicated, preserving any caller-supplied values) at `0 ms` even when `routing_enabled=False`. When `routing_enabled=True`, Level 1 (`"rules"`) matches compiled English `re.IGNORECASE` patterns, Level 2 (`"classifier"`) invokes bounded structured `call_llm` output (`RouteClassification`), and Level 3 (`"fallback"`) fans out to all three `DOCUMENT_TYPES` when credentials are unconfigured (`query_routing_skipped`) or classification fails (`query_routing_fallback`).
   - **Concurrent Prep & Provenance-Preserving Merge**: When both `QueryTransformer` and non-Level-0 `QueryRouter` run, `_prepare_query_and_route` executes them concurrently via `asyncio.gather` and adds wall-clock prep latency to `search_time_ms`. For `>= 2` target document types, `SemanticRetriever.search_by_queries` queries each `document_type` concurrently via `asyncio.gather`, fuses per-type sub-query lists, deduplicates `filtered_candidates` per target `document_type` (taking the first sub-query's count per group), and merges across document types using `round_robin_merge` without comparing raw vector distances or SQL RRF scores across families, capping to `retrieval_recall_top_k` before optional cross-encoder reranking.
13. **Pure Temporal Decay, Score Normalization & Deferred Boost Multipliers**:
   - **Pure Temporal Module ([`temporal.py`](../backend/src/aie_estimator/generation/rag/temporal.py))**: Exponential recency decay (`0.5 ** (age_days / half_life_days)`, default `TEMPORAL_DECAY_HALF_LIFE_DAYS=900`, `TEMPORAL_DECAY_ENABLED=true`) reads `document_metadata` first then chunk `metadata`, mapping `historical_budget` integer `year` to `date(year, 1, 1)`, `meeting_transcript` ISO `meeting_date` to `date`, and undated `technical_doc` or invalid dates to neutral `1.0`. `SemanticRetriever` accepts Python-only `reference_date` for deterministic testing without exposing it on HTTP.
   - **Non-Negative Score Normalization**: Before multiplying by recency weight, `normalize_base_score` applies numerically stable two-branch `sigmoid` to cross-encoder logits, raw RRF `score` for single-type `"hybrid"`, clamped cosine similarity `1.0 - min(max(distance, 0.0), 2.0) / 2.0` for single-type `"vector"`, and `1.0 / (position + 1)` for multi-type `round_robin_merge`. Decay runs strictly after cross-encoder reranking and before `_select_diverse_matches`, populating `SearchResult.final_score` while leaving raw `distance`, `score`, and `rerank_score` untouched.
   - **Deferred (YAGNI) Multipliers & Version Filters**: Dynamic sector/technology boost multipliers and `doc_version` filtering are intentionally omitted until measured ablation benchmarks justify them over hard SQL filters and temporal decay.
