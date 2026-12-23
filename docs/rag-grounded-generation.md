# RAG Grounded Generation

## Overview

The grounded generation stage completes the 5-stage RAG estimation pipeline (`reformulate -> retrieve -> context_assembly -> generate -> validate`), turning retrieved historical budget chunks into citation-verified, hours-based software effort estimates (also exposed over HTTP via `POST /api/v1/estimate/from-transcript` in [RAG API Security & Isolation](rag-api-security.md)).

- **Schemas**: [`rag_estimation.py`](../backend/src/aie_estimator/schemas/rag_estimation.py) defines `EstimateFromTranscriptRequest`, `SourceReference`, `SourceCitation`, `Assumption`, `TaskItem` (with `grounded` integrity validation), `WorkModule`, `Estimate`, `LineCitationStatus`, `LineCitation`, `CitationReport`, `RagEstimationResult`, and `AssembleResult` (`extra="forbid"`, `str_strip_whitespace=True`) aligned to historical hours units.
- **Context Assembly**: [`context_assembler.py`](../backend/src/aie_estimator/generation/rag/context_assembler.py) implements `_wrap_chunk`, `apply_u_order_pattern`, `truncate_to_token_budget`, and `build_context_block` using [`count_tokens`](../backend/src/aie_estimator/generation/rag/embedding/tokenizer.py) to truncate whole `<source>` blocks before optional Lost-in-the-Middle U-pattern reordering.
- **Multi-Query Retrieval**: [`SemanticRetriever.search_by_queries`](../backend/src/aie_estimator/generation/rag/retriever.py) consumes reformulated `sub_queries` via single-query delegation (`len == 1`) or one batched `embed_many` call, concurrent `asyncio.gather` repository lookups, and default `fusion="round_robin"` interleaving ([`round_robin_merge`](../backend/src/aie_estimator/generation/rag/fusion.py)) before applying the `max_chunks_per_document` limit once across the combined list, pinned explicitly to `document_types=["historical_budget"]`.
- **Prompt Templates & Validation**: [`rag_estimation/v2/`](../backend/src/aie_estimator/foundation/prompts/rag_estimation/v2/system.j2) (`system.j2`, `user.j2`; default while retaining `rag_estimation/v1/`) renders under `StrictUndefined` via [`render_rag_estimation_prompt`](../backend/src/aie_estimator/foundation/prompts/loader.py), and [`validation.py`](../backend/src/aie_estimator/generation/rag/validation.py) enforces `verify_citations` (`CitationReport`) and grounded-only `check_coherence`.
- **Verification CLI**: [`verify_citations_s11.py`](../backend/scripts/verify_citations_s11.py) runs `RagEstimator.estimate_from_transcript_with_details` against the live database and LLM (`--transcript`, optional `--output`) and prints the resulting `CitationReport`.
- **Orchestrator, Idempotency, Observability, Settings & DI**: [`RagEstimator`](../backend/src/aie_estimator/generation/rag/estimator.py) (`RagGenerationError`) orchestrates all five stages wrapped by [`log_stage`](../backend/src/aie_estimator/generation/rag/observability.py), supports retry-safe caching via [`IdempotencyStore`](../backend/src/aie_estimator/generation/rag/idempotency.py), calls [`call_llm`](../backend/src/aie_estimator/foundation/llm/__init__.py) with `GenerationOptions`, and is wired via [`get_rag_estimator`](../backend/src/aie_estimator/dependencies/rag_dependencies.py) and [`Settings`](../backend/src/aie_estimator/settings.py).

```mermaid
flowchart TD
    Start(["transcript + optional idempotency_key"]) --> IdemCheck{"IdempotencyStore.get"}
    IdemCheck -->|"Transcript hash mismatch"| Conflict(["IdempotencyConflictError"])
    IdemCheck -->|"Cache hit"| ReturnCached(["Return cached Estimate"])
    IdemCheck -->|"Miss or disabled"| Stage1["1. reformulation: QueryReformulator.reformulate"]

    Stage1 --> Stage2["2. retrieval: SemanticRetriever.search_by_queries"]
    Stage2 -->|"low_confidence = True"| ShortCircuit["Build insufficient Estimate"]
    Stage2 -->|"Qualifying chunks"| Stage3["3. context_assembly: build_context_block"]

    Stage3 -->|"kept_chunks empty"| ShortCircuit
    ShortCircuit --> CacheAndReturn(["Cache if key set and return Estimate"])

    Stage3 -->|"kept_chunks non-empty"| Stage4["4. generation: call_llm → Estimate"]
    Stage4 --> Stage5["5. validation: verify_citations + check_coherence"]

    Stage5 -->|"Valid and coherent"| CacheAndReturn
    Stage5 -->|"Dangling citations or incoherent"| Retry["Single corrective retry: call_llm with correction"]
    Retry -->|"Still incoherent"| Failed(["RagGenerationError"])
    Retry -->|"Coherent with dangling citations"| Degrade["Keep dangling citations visible → confidence = low"]
    Retry -->|"Valid and coherent"| CacheAndReturn
    Degrade --> CacheAndReturn
```

---

## Usage Examples

### Direct Service Invocation

```python
from aie_estimator.generation.rag.estimator import RagEstimator

estimator = RagEstimator(
    reformulator=reformulator,
    retriever=retriever,
    model="reasoner-fast",
    max_output_generation_tokens=8000,
    max_input_context_tokens=4000,
    use_u_pattern=True,
)
estimate = await estimator.estimate_from_transcript(raw_transcript, k=5, mode="vector")

# estimate.confidence            -> "medium" | "high" | "low" | "insufficient"
# estimate.total_estimated_hours -> sum of grounded TaskItem estimated_hours (or None)
# estimate.modules[i].tasks[j]   -> grounded flag + SourceReference (chunk_id, document_id, evidence)
# estimate.sources               -> top-level SourceCitation records
# estimate.assumptions           -> explicit assumptions for ungrounded client requirements
```

### Environment Overrides

```env
RAG_INPUT_CONTEXT_MAX_TOKENS=4000
RAG_CONTEXT_USE_U_PATTERN=true
RAG_GENERATION_MODEL=reasoner-fast
RAG_OUTPUT_GENERATION_MAX_TOKENS=8000
RAG_ESTIMATION_PROMPT_VERSION=v2
```

---

## Technical Considerations

1. **XML Escaping & Boundary Neutralization**: `_wrap_chunk` escapes every `<source>` attribute value with `html.escape(..., quote=True)`, omits nullable attributes (including `distance` when `None` in lexical-only hybrid hits), and neutralizes embedded `</source>` / `</sources>` tags inside chunk content so untrusted text cannot break prompt XML framing.
2. **Whole-Chunk Truncation Before U-Pattern Reordering**: `truncate_to_token_budget` counts BPE (Byte Pair Encoding) tokens over wrapped `<source>` blocks plus `"\n\n"` separator overhead in incoming relevance order and breaks on the first chunk that overflows `max_input_context_tokens`. When `use_u_pattern=True` (wired from `RAG_CONTEXT_USE_U_PATTERN`), `build_context_block` calls `apply_u_order_pattern` afterward (`[c0, c2, c4, c3, c1]`) so low-ranked tail chunks are never promoted ahead of top evidence.
3. **Zero-LLM Short-Circuiting**: When `search_by_queries` returns `low_confidence=True` or `build_context_block` keeps zero chunks (`empty_context`), `RagEstimator` emits `rag_estimation_short_circuited` and returns a deterministic `confidence="insufficient"` `Estimate` (`total_estimated_hours=None`, `duration_weeks=None`, `modules=[]`, `sources=[]`) without invoking `call_llm`.
4. **Line-Level Citation Verification, Mixed Grounding Coherence & Non-Stripping Visibility**: `TaskItem` enforces per-line grounding integrity at the Pydantic boundary (`grounded=True` requires non-empty `SourceReference` entries with `chunk_id`, `document_id`, and verbatim `evidence` plus non-null `estimated_hours`; `grounded=False` requires `sources=[]` and `estimated_hours=None`). Post-generation, [`verify_citations`](../backend/src/aie_estimator/generation/rag/validation.py) audits both `modules[].tasks[]` (`"grounded"`, `"dangling"`, `"insufficient"`) and top-level `estimate.sources` into a `CitationReport`, while `check_coherence` ensures non-`insufficient` estimates sum `estimated_hours` across `grounded=True` tasks only (`> 0`). `RagEstimator` runs at most one corrective retry with `<correction>` feedback on dangling citations or coherence failure; persistent coherence failures emit `rag_estimation_failed` (`error_type="coherence_violation"`) and raise `RagGenerationError`, while unrepaired dangling citations emit `rag_citations_dangling_detected` (`warning`), remain visible on `Estimate` without stripping, and downgrade `confidence` to `"low"`.
5. **Credential-Gated DI & Non-PII Telemetry**: `get_rag_estimator` returns `None` when `get_query_reformulator` is `None` (no chat LLM key configured) and injects the app-state scoped `IdempotencyStore` singleton so matching `idempotency_key` replays (including short-circuited `insufficient` estimates) return cached results before `reformulation` while mismatched transcripts raise `IdempotencyConflictError`. `log_stage` (`rag_stage_started`, `rag_stage_completed`, `rag_stage_failed`), `rag_idempotency_hit`, `rag_estimation_short_circuited`, `rag_citations_verified`, `rag_citations_dangling_detected`, `rag_estimation_completed` (`dangling_citations_count`), and `rag_estimation_failed` record only request IDs, counts, confidence, model, cost, latency, and error types—never raw transcripts, queries, or chunk text.
6. **Historical-Budget Isolation (`document_types=["historical_budget"]`)**: `RagEstimator.estimate_from_transcript` passes `document_types=["historical_budget"]` directly to `retriever.search_by_queries` on every retrieval call while preserving any reformulated `client_sectors` filter without mutating `reformulation.filters`, ensuring meeting transcripts and technical docs never enter budget-only `<source>` XML context.
