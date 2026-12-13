# RAG API Security & Isolation

## Overview

The RAG HTTP surface separates chunk retrieval (`POST /api/v1/retrieval/search`) from LLM-backed transcript estimation (`POST /api/v1/estimate/from-transcript`) while keeping existing `POST /api/v1/search`, static CAG `POST /api/v1/estimate`, and `/api/v1/sessions/*` routes unchanged:

- **Isolated Routers & Shared Search Helper**: [`retrieval_router.py`](../backend/src/aie_estimator/api/retrieval_router.py) delegates to [`execute_search`](../backend/src/aie_estimator/api/rag/search_execution.py) (shared with [`search_router.py`](../backend/src/aie_estimator/api/search_router.py)), and [`rag_estimate_router.py`](../backend/src/aie_estimator/api/rag_estimate_router.py) validates [`EstimateFromTranscriptRequest`](../backend/src/aie_estimator/schemas/rag_estimation.py) before invoking [`RagEstimator`](../backend/src/aie_estimator/generation/rag/estimator.py).
- **Constant-Time Differentiated API Keys**: [`api/rag/security.py`](../backend/src/aie_estimator/api/rag/security.py) defines `require_retrieval_key` and `require_estimate_key` using FastAPI `APIKeyHeader(name="X-API-Key", auto_error=False)` and UTF-8 `secrets.compare_digest` against [`Settings.retrieval_api_key`](../backend/src/aie_estimator/settings.py) (`RETRIEVAL_API_KEY`) and [`Settings.estimate_api_key`](../backend/src/aie_estimator/settings.py) (`ESTIMATE_API_KEY`).
- **Zero-Dependency Rate Limiting**: [`api/rag/rate_limiting.py`](../backend/src/aie_estimator/api/rag/rate_limiting.py) implements `RateLimiter`, `RateLimitExceededError`, `api_key_identifier`, and `rate_limit_exceeded_handler` using atomic async Redis pipelines (`INCR` + `EXPIRE ... NX`) with automatic in-memory fallback (`120/min` retrieval, `10/min` estimate via [`rag_dependencies.py`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) and shared Redis helpers in [`redis_utils.py`](../backend/src/aie_estimator/utils/redis_utils.py)).
- **Retry-Safe Idempotency**: [`idempotency.py`](../backend/src/aie_estimator/generation/rag/idempotency.py) provides `IdempotencyStore`, `IdempotencyConflictError`, and `hash_transcript` (24-hour default TTL via `IDEMPOTENCY_TTL_SECONDS`, SHA-256 transcript digest conflict detection).
- **Correlated Observability**: [`server.py`](../backend/src/aie_estimator/server.py) binds `X-Request-ID` into `structlog.contextvars` (including on HTTP `500` error responses) and exposes `X-Request-ID` + `Retry-After` in CORS; [`observability.py`](../backend/src/aie_estimator/generation/rag/observability.py) wraps all five estimation stages with `log_stage`.

---

## Usage Examples

### Authenticated Chunk Retrieval (`POST /api/v1/retrieval/search`)

```bash
curl -sS -X POST http://localhost:8000/api/v1/retrieval/search \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $RETRIEVAL_API_KEY" \
  -H "X-Request-ID: req-ret-001" \
  -d '{"query": "OAuth2 fintech portal", "k": 5, "mode": "hybrid"}'
```

### Idempotent RAG Estimation (`POST /api/v1/estimate/from-transcript`)

```bash
curl -sS -X POST http://localhost:8000/api/v1/estimate/from-transcript \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ESTIMATE_API_KEY" \
  -H "X-Request-ID: req-est-001" \
  -d '{
    "transcript": "Client needs an OAuth2 customer portal with admin audit logs.",
    "idempotency_key": "portal-2026-001",
    "k": 5,
    "mode": "vector"
  }'
```

### Environment Configuration

```ini
RETRIEVAL_API_KEY=replace-with-retrieval-secret
ESTIMATE_API_KEY=replace-with-estimate-secret
RETRIEVAL_RATE_LIMIT_PER_MINUTE=120
ESTIMATE_RATE_LIMIT_PER_MINUTE=10
IDEMPOTENCY_TTL_SECONDS=86400
```

---

## Technical Considerations

1. **Fail-Closed Constant-Time Auth & Cross-Endpoint Isolation**: `_verify_api_key` in [`api/rag/security.py`](../backend/src/aie_estimator/api/rag/security.py) encodes both operands as UTF-8 bytes before calling `secrets.compare_digest` and rejects requests with HTTP `401` and `WWW-Authenticate: X-API-Key` whenever the configured `SecretStr` is `None` or blank, the header is missing, or the key mismatches. Placing `require_retrieval_key` / `require_estimate_key` ahead of rate-limit dependencies ensures unauthenticated callers fail with `401` before touching rate-limit counters.
2. **Non-PII Rate-Limit Bucketing & Fail-Closed Redis Fallback**: `RateLimiter._build_bucket_key` hashes the caller identifier (`X-API-Key` header or fallback client IP) with SHA-256 (`[:16]`) under `ratelimit:<scope>:<id_hash>:<window_bucket>`, ensuring raw API keys never reach Redis keys or logs. On `RedisError`, `RateLimiter.check` logs `rate_limit_redis_unavailable` and switches to process-local monotonic-clock buckets rather than failing open; `rate_limit_exceeded_handler` returns HTTP `429` JSON with `Retry-After`.
3. **Transcript-Hash Idempotency Conflict Protection**: `EstimateFromTranscriptRequest.idempotency_key` restricts caller keys to `[A-Za-z0-9._-]{1,128}` at the schema boundary, and `IdempotencyStore` stores `{"transcript_hash": "<sha256>", "estimate": <Estimate>}` without persisting raw transcript text. Replays matching both `idempotency_key` and `hash_transcript(transcript)` (verified via UTF-8 `secrets.compare_digest`) short-circuit before `reformulation` (including cached short-circuited `confidence="insufficient"` estimates); mismatched transcripts raise `IdempotencyConflictError` mapped to HTTP `409` without overwriting the cached entry.
4. **Sanitized Error Mapping & App-State Lifespan Teardown**: `POST /api/v1/estimate/from-transcript` maps `estimator is None`, `RetrieverUnavailableError`, and `openai.RateLimitError` to `503`; `IdempotencyConflictError` to `409`; `openai.APIError`, `QueryReformulationError`, and `RagGenerationError` to `502`; and `ValueError` to `422`. `RateLimiter` and `IdempotencyStore` lazy singletons live on `app.state` via [`rag_dependencies.py`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) and are closed by [`Server.lifespan`](../backend/src/aie_estimator/server.py) only when initialized.
