# Observability: Structured Logging, Distributed Tracing, and LLM Telemetry

## Overview

The observability architecture in `aie-estimator` combines structured logging, standardized lifecycle events, and distributed tracing:

1. **Structured Logging**: Powered by [structlog](https://www.structlog.org/) and bridged to the Python standard library `logging` subsystem in [`logging.py`](../backend/src/aie_estimator/logging.py), providing formatted ANSI console output for development and structured JSON output for production.
2. **Lifecycle Event Taxonomy**: Standardizes application and domain event names under the `<entity>_<action>_<phase>` convention.
3. **Distributed Tracing & LLM Observability**: Uses OpenTelemetry and OpenInference in [`telemetry.py`](../backend/src/aie_estimator/telemetry.py) to instrument FastAPI and LiteLLM, exporting spans over gRPC (`:4317`) to an [Arize Phoenix](https://docs.arize.com/phoenix) container backed by embedded DuckDB.

---

## Usage Examples

### 1. Declaring a Module Logger and Emitting Events

```python
from typing import Final
import structlog

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

# Standardized lifecycle events: started, completed, failed
log.info("estimation_generation_started", engine=opts.engine, model=opts.model)
log.info("estimation_generation_completed", latency_ms=elapsed_ms, cost_usd=cost, usage=usage)
```

### 2. Running Arize Phoenix via Docker Compose

```bash
docker compose -f docker/docker-compose.dev.yml up -d phoenix redis
```
Access the Phoenix web console at `http://localhost:6006` to inspect execution traces, latency distributions, and token usage.

### 3. Enabling OpenTelemetry Tracing

Enable tracing in `.env.dev` or the deployment environment:

```ini
ENABLE_OTEL_TRACING=true
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
```

---

## Technical Considerations

1. **Event Naming Taxonomy**: Event names use `<entity>_<action>_<phase>` snake_case format (e.g. `estimation_request_received`, `exact_cache_entry_retrieved`, `semantic_cache_lookup_evaluated`, `litellm_router_call_failed`, `session_turn_observed`). Consult individual modules in [`aie_estimator/`](../backend/src/aie_estimator/) for domain-specific event tokens.
2. **Unified Per-Turn Session Telemetry (`session_turn_observed`)**: [`finalize_session_turn`](../backend/src/aie_estimator/domain/session_turns_service.py) emits a single `session_turn_observed` event (and stores the matching [`TurnObservation`](../backend/src/aie_estimator/generation/conversation/models.py) on `Session.last_turn_observed`) for both standard and ACB conversational turns, aggregating `turn_index`, `session_id`, `enriched_transcript_chars`, `attachments_total_chars`, `attachments_truncated_chars`, `messages_in_window`, `anchors_count`, `summary_chars`, full-turn `tokens_in` / `tokens_out` (Actor/Critic plus compression and metadata extraction), `cost_usd` (preserved as `None` whenever primary generation lacks pricing), full-turn `latency_ms`, `cache_hit_kind="none"`, and `last_resolved_tier`. `estimation_generation_completed` logs per-dispatch single-call latency, while `estimation_session_completed` and `estimation_acb_completed` emit lifecycle/governance attributes (`session_id`, `tier`, and for ACB `final_decision`, `iterations_run`) without duplicating per-turn telemetry.
3. **Trace-Log Correlation**: `inject_opentelemetry_context` in [`telemetry.py`](../backend/src/aie_estimator/telemetry.py) injects active `trace_id` and `span_id` hex strings into structlog event dictionaries when tracing is active.
4. **Storage Architecture**: Arize Phoenix uses embedded DuckDB inside the container at `/root/.phoenix` (persisted to `./volumes/phoenix_data`), performing vectorized columnar queries over trace spans without requiring an external database cluster.
5. **Third-Party Log Suppression**: `configure_logging()` in [`logging.py`](../backend/src/aie_estimator/logging.py) suppresses noisy third-party loggers (`asyncio`, `psycopg`, `uvicorn.error`) to `WARNING`, while preserving HTTP access logs in `uvicorn.access`.
6. **Lifecycle Isolation**: Telemetry initialization in [`telemetry.py`](../backend/src/aie_estimator/telemetry.py) short-circuits immediately when `ENABLE_OTEL_TRACING=false`, eliminating background network polling and unmocked loopback socket overhead during testing.
7. **Offline Ingestion Tracing & PII Hygiene**: [`_run_ingestion_job`](../backend/src/aie_estimator/api/ingestion_router.py) opens an isolated `ingestion.run` OTel root span linked to the triggering HTTP `SpanContext` via `Link` and emits `<entity>_<action>_<phase>` events (`ingestion_job_started`, `ingestion_job_completed`, `ingestion_job_failed`, `ingestion_pii_completed`, `ingestion_pii_skipped`, `ingestion_pii_erasure_completed`, `ingestion_inspection_started`, `ingestion_inspection_completed`, `ingestion_inspection_failed`, `pseudonym_mapping_created`). Structured logs never emit `postgres_password` or plaintext PII.
8. **RAG Chunking, Comparison & Embedding Telemetry**: [`finalize_chunking_result()`](../backend/src/aie_estimator/generation/rag/chunking/helpers.py) emits `budget_chunking_completed` (`strategy`, `budgets`, `chunks`, `tokens`, `latency_ms`) across all six budget chunking strategies and `transcript_chunking_completed` (`strategy`, `transcripts`, `chunks`, `tokens`, `latency_ms`) in [`TopicSegmentationChunker`](../backend/src/aie_estimator/generation/rag/chunking/transcript.py) without logging raw chunk text, client company names, or speaker PII; [`PropositionalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/propositional.py) and [`ContextualRetrievalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/contextual_retrieval.py) emit `propositional_decomposition_failed` and `contextual_enrichment_failed` warnings on per-component fallback. [`ChunkingComparator`](../backend/src/aie_estimator/generation/rag/analysis/comparison.py) emits `chunking_comparison_started` (`strategies`, `budgets`), `chunking_comparison_strategy_skipped` (`strategy`, `reason`), and `chunking_comparison_completed` (`evaluated`, `skipped`, `budgets`). [`OpenAIEmbedder`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py) emits `embedding_batch_completed` (`chunks`, `tokens`, `latency_ms`, `model`) per API batch and `embedding_batch_rate_limit_hit` (`attempt`, `retry_in_s`, `model`) when scheduling backoff retries, without logging raw input texts or API keys. The [`embeddings_router`](../backend/src/aie_estimator/api/embeddings_router.py) wraps `POST /api/v1/embeddings/ingest` in an `embeddings.ingest` span (`embeddings.source_path`, `embeddings.document_type`, `embeddings.strategy`, `embeddings.model`, `embeddings.budget_id`, `embeddings.document_id`, `embeddings.chunks_created`, `embeddings.embedding_dimension`, `embeddings.ingestion_time_ms`, `embeddings.total_tokens`, `embeddings.estimated_cost_usd`, `embeddings.duplicate_document_id`) and emits `embedding_ingest_started` (`source_path`, `document_type`, `strategy`, `budget_id`), `embedding_ingest_duplicate` (`source_path`, `document_id`, `strategy`), `embedding_ingest_completed` (`source_path`, `document_type`, `strategy`, `document_id`, `chunks_created`, `embedding_dimension`, `ingestion_time_ms`, `total_tokens`, `estimated_cost_usd`), and `embedding_ingest_failed` (`reason`, `strategy`, plus `error_type` and a 300-character `error` when an exception caused it), never logging chunk text, raw vectors, or `client_metadata.name`.
9. **RAG Semantic & Hybrid Search Telemetry**: [`execute_search`](../backend/src/aie_estimator/api/rag/search_execution.py) (shared by [`search_router`](../backend/src/aie_estimator/api/search_router.py) and [`retrieval_router`](../backend/src/aie_estimator/api/retrieval_router.py)) wraps `POST /api/v1/search` and `POST /api/v1/retrieval/search` in a `rag.search` span (`search.mode`, `search.k`, `search.rerank`, `search.query_length`, `search.model`, `search.ef_search`, `search.has_filters`, `search.filter_count`, `search.filter_fields`, `search.iterative_scan`, `search.results_count`, `search.time_ms`, `search.embedding_time_ms`, `search.db_time_ms`, `search.rerank_time_ms`, `search.low_confidence`) and emits `search_query_started` (`mode`, `k`, `rerank`, `query_length`, `has_filters`, `filter_count`, `filter_fields`), `search_query_completed` (`mode`, `k`, `rerank`, `results_count`, `search_time_ms`, `embedding_time_ms`, `db_time_ms`, `rerank_time_ms`, `low_confidence`, `has_filters`, `filter_count`), and `search_query_failed` (`mode`, `reason`, `k`, plus `error_type` and a 300-character `error` when an exception caused it), never logging raw query text, raw vectors, filter values, or chunk content. Similarly, [`VectorStoreRepository`](../backend/src/aie_estimator/foundation/persistence/repositories/vector_store.py) (`search_by_cosine_distance` and `search_hybrid`) emits `vector_chunks_searched` (`mode`, `k`, `results_count`, `distance_threshold`, `has_filters`, `filter_count`, `iterative_scan`, `ef_search`) without raw query text or filter values, and [`CrossEncoderReranker`](../backend/src/aie_estimator/generation/rag/reranker.py) emits `reranker_load_completed` (`model`, `load_ms`) and `reranker_score_completed` (`model`, `pairs`, `score_ms`) without query or document text.
10. **RAG Grounded Generation Telemetry**: [`RagEstimator`](../backend/src/aie_estimator/generation/rag/estimator.py) emits `rag_estimation_short_circuited` (`request_id`, `reason`, `mode`, plus `sub_query_count` or `dropped_chunks`) when retrieval returns `low_confidence` or all chunks overflow `max_input_context_tokens`, `rag_estimation_completed` (`request_id`, `confidence`, `kept_chunks`, `dropped_chunks`, `context_tokens`, `retried`, `stripped_citations`, `model`, `cost_usd`) on validated generation, `rag_estimation_failed` (`request_id`, `error_type`, `model`, `retried`) on provider errors or persistent coherence violations, and `rag_idempotency_hit` (`request_id`, `key_prefix`, `confidence`) on idempotent replay—without logging raw transcripts, queries, or chunk text. See [RAG Grounded Generation](rag-grounded-generation.md).
11. **`X-Request-ID` Correlation Middleware & Stage Observability (`log_stage`)**: [`Server._register_request_id_middleware`](../backend/src/aie_estimator/server.py) reads incoming `X-Request-ID` headers (or generates a UUIDv4 fallback), binds `request_id` into `structlog.contextvars` inside a `try/finally` block, echoes `X-Request-ID` on every response (including HTTP `500`), and exposes `X-Request-ID` and `Retry-After` via CORS. [`log_stage`](../backend/src/aie_estimator/generation/rag/observability.py) (paired with `get_current_request_id`) wraps each of the five RAG pipeline stages (`reformulation`, `retrieval`, `context_assembly`, `generation`, `validation`) in a `rag.stage.<stage>` OpenTelemetry child span and emits `rag_stage_started`, `rag_stage_completed` (`duration_ms`), and `rag_stage_failed` (`duration_ms`, `error_type`) correlated by `request_id`. Rate-limit and idempotency subsystems emit `rate_limit_exceeded`, `rate_limit_redis_unavailable`, `rate_limit_close_failed`, `idempotency_redis_unavailable`, `idempotency_deserialization_failed`, `idempotency_conflict_detected`, and `idempotency_close_failed` without raw keys or transcripts; see [RAG API Security & Isolation](rag-api-security.md).
