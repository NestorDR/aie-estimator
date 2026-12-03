# RAG Embedding & Tokenization

## Overview

The RAG embedding layer provides asynchronous, batched OpenAI vector generation and model-aware BPE token counting under [`../backend/src/aie_estimator/generation/rag/embedding/`](../backend/src/aie_estimator/generation/rag/embedding/):

1. **Tokenizer** ([`tokenizer.py`](../backend/src/aie_estimator/generation/rag/embedding/tokenizer.py)): Exposes `count_tokens()`, resolving and caching `tiktoken` encodings from `Settings.embedding_model` with `cl100k_base` fallback on unknown models.
2. **Async Embedder** ([`embedder.py`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py)): Exposes `OpenAIEmbedder.embed_one()` and `OpenAIEmbedder.embed_many()` over `AsyncOpenAI.embeddings.create` with configurable batching and `asyncio.sleep` exponential backoff on `RateLimitError`.
3. **Configuration, DI & Pricing**: Externalizes `embedding_model`, `embedding_dimensions`, and `embedding_batch_size` in [`Settings`](../backend/src/aie_estimator/settings.py), wires `get_openai_client()` ([`dependencies/common_dependencies.py`](../backend/src/aie_estimator/dependencies/common_dependencies.py)), `get_embedder()`, `get_chunker_registry()`, and `get_rag_ingest_service()` ([`dependencies/rag_dependencies.py`](../backend/src/aie_estimator/dependencies/rag_dependencies.py)), and centralizes `text-embedding-3-small` pricing (`$0.02 / 1M` input tokens) in [`pricing.py`](../backend/src/aie_estimator/foundation/llm/pricing.py).
4. **Transactional Ingest Endpoint** ([`embeddings_router.py`](../backend/src/aie_estimator/api/embeddings_router.py), [`ingest_service.py`](../backend/src/aie_estimator/generation/rag/ingest_service.py)): `POST /api/v1/embeddings/ingest` delegates single-document ingestion (`source_path`, `document_type="historical_budget"`, `content`, optional `strategy="structural"`) to `RagIngestService`, which pre-checks `find_document_id()`, chunks and embeds outside any DB transaction, and persists `public.documents` + `public.chunks` atomically via [`VectorStoreRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py), returning `EmbeddingIngestResponse` (`200 OK`) or `EmbeddingConflictResponse` (`409 Conflict` with top-level `detail` and `document_id`).
5. **Cosine Similarity, Percentile & CLIs** ([`similarity.py`](../backend/src/aie_estimator/generation/rag/analysis/similarity.py), [`compare.py`](../backend/scripts/compare.py), [`compare_chunkers.py`](../backend/scripts/compare_chunkers.py), [`SANITY_CHECK.md`](../backend/src/aie_estimator/generation/rag/SANITY_CHECK.md)): Computes `cosine_similarity()` and `percentile()` using Python stdlib only, exposes `scripts/compare.py` (`--1st` / `--2nd`, wrapped by [`compare_texts.cmd`](../backend/auto/compare_texts.cmd)) and `scripts/compare_chunkers.py` (`--json` / `--plain-text`), and records the live three-pair sanity check baseline.

---

## Usage Examples

```python
from aie_estimator.dependencies import get_embedder, get_openai_client
from aie_estimator.foundation.llm.pricing import estimate_cost
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.settings import get_settings

settings = get_settings()
embedder = get_embedder(get_openai_client())
tokens = count_tokens("OAuth 2.0 authentication backend")
cost_usd = estimate_cost(settings.embedding_model, tokens_in=tokens, tokens_out=0)
```

```bash
curl -X POST http://localhost:8000/api/v1/embeddings/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_path": "data/budgets/budget_2024_q1.json", "document_type": "historical_budget", "content": <HistoricalBudget>}'
```

A sample `budgets` payload is available at [`budgets_sample.json`](../backend/data/samples/budgets_sample.json).

```bash
# Local (from backend/)
uv --directory backend run python scripts/compare.py \
  --1st "Backend services" \
  --2nd "API development"

# Windows wrapper (from backend/)
auto\compare_texts.cmd --1st "Backend services" --2nd "API development"

# Inside the production Docker container
docker compose -f docker/docker-compose.prod.yml exec estimator \
  python scripts/compare.py --1st "Backend services" --2nd "API development"
```

---

## Technical Considerations

1. **Non-Blocking Retries**: `get_openai_client()` caches a single `AsyncOpenAI(..., max_retries=0)` client so `OpenAIEmbedder._create_batch()` owns retry timing across `(1, 2, 4)` second `asyncio.sleep` waits without SDK retry amplification. Non-rate-limit exceptions propagate immediately.
2. **Native Dimension Preservation**: `OpenAIEmbedder` delegates to [`resolve_request_dimensions()`](../backend/src/aie_estimator/utils/embeddings_utils.py) to omit `dimensions` from OpenAI API payloads whenever `Settings.embedding_dimensions` matches the configured model's native size in `EMBEDDING_NATIVE_DIMENSIONS`, forwarding `dimensions` for non-native sizes and unknown models.
3. **Missing Key Handling**: `get_openai_client()` and `get_embedder()` return `None` when `OPENAI_API_KEY` is unset or blank; the ingest endpoint answers `503` with a generic message.
4. **CAG Coexistence**: [`generation/cag/semantic.py`](../backend/src/aie_estimator/generation/cag/semantic.py) retains its own `AsyncOpenAI` wiring until Session 7 live unifies CAG and RAG embedding clients.
5. **Ingest Error Mapping & Duplicate Guard**: Duplicate `source_path` submissions (from pre-check or concurrent `ON CONFLICT` race) return HTTP `409 Conflict` via `JSONResponse` with top-level `detail` and `document_id`. Missing `db_pool` (`ConnectionError`), `psycopg.Error`, missing `embedder`/`chunker`, and `RateLimitError` (after retries) map to `503`, other `openai.APIError` to `502`, and any other exception to `500`. `RateLimitError` subclasses `APIError`, and `psycopg.Error` is caught before `Exception`, so both precede their parent clauses.
6. **Transactional Timing & PII Hygiene**: `RagIngestService` runs `find_document_id()` before chunking/embedding to avoid wasted API calls on duplicates, executes `chunk()` and `embed_many()` outside DB transactions so pool connections are never held across HTTP retries, and commits `documents` + `chunks` atomically only after embedding succeeds (zero orphaned rows). `doc_metadata` excludes `client_metadata.name`. `total_tokens` and `estimated_cost_usd` are recorded in OTel/structlog telemetry.
7. **Pure-Stdlib Similarity & Container Packaging**: [`cosine_similarity()`](../backend/src/aie_estimator/generation/rag/analysis/similarity.py) uses only `math.sqrt` and Python built-ins (no `numpy` or `scikit-learn`), returning `0.0` on zero-norm/empty vectors and raising `ValueError` on mismatched dimensions. [`backend/Dockerfile`](../backend/Dockerfile) copies `scripts/` into `/app/scripts/` so `scripts/compare.py` runs identically inside the container without `sys.path` hacks.
