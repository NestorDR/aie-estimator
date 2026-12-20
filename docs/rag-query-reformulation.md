# RAG Query Reformulation

## Overview

The query reformulation stage sits at the entry of the RAG pipeline to distill raw, noisy client meeting transcripts into structured search briefs, concise per-capability retrieval queries, and conservative metadata filters before embedding or full-text search runs.

- **Schemas**: [`query_reformulation.py`](../backend/src/aie_estimator/schemas/query_reformulation.py) defines `QueryScale`, `EstimationQuery` (`extra="forbid"`, `str_strip_whitespace=True`, up to 8 `capabilities`), and `ReformulationResult`.
- **Prompt Templates**: [`query_reformulation/v1/`](../backend/src/aie_estimator/foundation/prompts/query_reformulation/v1/system.j2) provides `system.j2`, `user.j2`, and `fallback_system.j2`, rendered under `StrictUndefined` by [`render_query_reformulation_prompt`](../backend/src/aie_estimator/foundation/prompts/loader.py) and [`render_query_reformulation_fallback_prompt`](../backend/src/aie_estimator/foundation/prompts/loader.py).
- **Service & Pure Helpers**: [`query_reformulator.py`](../backend/src/aie_estimator/generation/rag/query_reformulator.py) implements `QueryReformulator`, `QueryReformulationError`, `compose_search_text`, `compose_search_queries`, and `build_search_filters`, reusing [`call_llm`](../backend/src/aie_estimator/foundation/llm/__init__.py) and `GenerationOptions`.
- **Configuration & DI**: [`Settings`](../backend/src/aie_estimator/settings.py) exposes `query_reformulator_model` (default `"reasoner-fast"`) and `query_reformulator_max_tokens` (`ge=1`, default `6000`), documented in [`.env.example`](../backend/src/aie_estimator/.env.example) and wired through [`get_query_reformulator`](../backend/src/aie_estimator/dependencies/rag_dependencies.py).

---

## Usage Examples

### Direct Service Invocation

```python
from aie_estimator.generation.rag.query_reformulator import QueryReformulator

reformulator = QueryReformulator(model="reasoner-fast", max_tokens=6000)
result = await reformulator.reformulate(raw_transcript)

# result.query       -> EstimationQuery(function=..., capabilities=[...], sector=...)
# result.search_text -> "Patient telemedicine portal, Python FastAPI, healthcare, ES, GDPR"
# result.sub_queries -> ["video consultation", "electronic prescriptions"]
# result.filters     -> SearchFilters(client_sectors=["healthcare"])
# result.used_fallback -> False
```

### Environment Overrides

```env
QUERY_REFORMULATOR_MODEL=reasoner-fast
QUERY_REFORMULATOR_MAX_TOKENS=6000
```

---

## Technical Considerations

1. **Hybrid Brief + Per-Capability Decomposition**: Embedding a multi-hundred-token transcript verbatim dilutes multiple requirements into one vector and causes PostgreSQL `plainto_tsquery` to AND-join conversational prose into zero lexical hits. `compose_search_queries` returns concise per-capability queries (stripped and case-insensitively deduplicated) whenever at least 2 distinct non-blank capabilities are extracted, appends the single capability to `compose_search_text(structured_query)` (unless already covered case-insensitively) when exactly 1 capability is present, and returns `[compose_search_text(structured_query)]` for zero-capability or degraded briefs.
2. **Conservative Metadata Filter Projection**: `EstimationQuery.sector` accepts `str | None` so out-of-corpus verticals (such as `"aerospace"`) are preserved in `search_text` without failing validation. `build_search_filters` lowercases `sector` and projects it to `SearchFilters.client_sectors` only when it matches the closed corpus `Sector` vocabulary (`"finance"`, `"ecommerce"`, `"healthcare"`, `"industrial"`, `"education"`, `"government"`, `"logistics"`, `"media"`). Technologies, countries, and regulations remain in search text rather than hard equality filters to avoid snake_case mismatches and zero-hit collapses.
3. **Logged Degraded Rewrite Fallback**: On `LLMProviderError` or `ValidationError` during primary structured extraction, `QueryReformulator` emits a non-PII `query_reformulation_fallback` warning (`reason="structured_extraction_failed"`, `error_type`, `model`, `transcript_chars`) and runs one degraded `call_llm` pass with a single-field `_RewrittenQuery` wrapper (`used_fallback=True`, `filters=None`). If the fallback also fails, it logs `query_reformulation_failed` and raises `QueryReformulationError`.
4. **Credential-Gated DI & Single Validation Boundary**: `get_query_reformulator` checks `_has_any_llm_api_key(settings)` and resolves to `None` when no chat LLM key is configured, preventing startup failures. Output token bounds (`ge=1`) are validated once in `Settings`, and blank transcripts raise `ValueError` at `QueryReformulator.reformulate()` before any LLM call.
5. **Non-PII Structured Telemetry**: `query_reformulation_completed`, `query_reformulation_fallback`, and `query_reformulation_failed` log only counts, model identifiers, active filter field names, error types, cost, and `transcript_chars` — never raw transcript prose or client secrets.
