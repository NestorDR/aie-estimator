# RAG Chunking Strategies & Embedding Schemas

## Overview

The RAG chunking layer converts normalized component-based historical budgets into embeddable chunks with contextual headers, filterable non-embedded metadata, and per-call telemetry:

1. **Embedding Pipeline Schemas** ([`embeddings.py`](../backend/src/aie_estimator/schemas/embeddings.py)): Strict Pydantic v2 contracts (`ClientMetadata`, `BudgetComponent` with optional `module`, `HistoricalBudget`, `Chunk`, `ChunkingResult`, `EmbeddingIngestRequest`, `EmbeddingIngestResponse`, `EmbeddingConflictResponse`) enforcing `extra="forbid"`, closed `Sector` (`8` values: `"finance"`, `"ecommerce"`, `"healthcare"`, `"industrial"`, `"education"`, `"government"`, `"logistics"`, `"media"`)/`Complexity`/`ChunkingStrategy`/`DocumentType` literals, non-empty collections, and non-negative numeric bounds.
2. **Async Chunker Protocol** ([`protocol.py`](../backend/src/aie_estimator/generation/rag/chunking/protocol.py)): Structural `Chunker(Protocol)` contract (`strategy_name: str` and `async def chunk(budgets) -> ChunkingResult`) returning an immutable `ChunkingResult(chunks, extra_api_calls, extra_cost_usd, latency_ms)` without mutable instance state.
3. **Structural JSON Chunker & Shared Helpers** ([`structural.py`](../backend/src/aie_estimator/generation/rag/chunking/structural.py), [`helpers.py`](../backend/src/aie_estimator/generation/rag/chunking/helpers.py)): `JSONStructuralChunker` (`strategy_name="structural"`) plus shared `serialize_budget()` (client-safe full-budget prose), `render_component_text()`, `component_metadata()`, `derive_chunk_type()` (canonical `chunks.chunk_type` mapping across all strategies), `build_chunk_metadata()` (non-mutating JSONB enrichment preserving `chunk_id` and `token_count` without duplicating document-level `strategy`), and `finalize_chunking_result()`, producing 1:1 component-to-chunk records with `{budget_id}::{component_id}` identifiers and exact BPE `token_count` via [`count_tokens()`](../backend/src/aie_estimator/generation/rag/embedding/tokenizer.py).
4. **Deterministic Strategies** ([`strategies/`](../backend/src/aie_estimator/generation/rag/chunking/strategies/)):
   - [`RecursiveChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/recursive.py) (`strategy_name="recursive"`): Zero-LangChain native recursive separator splitting (`"\n\n"`, `"\n"`, `". "`, `" "`, `""`) targeting `512` tokens with `80` overlap tokens and `tiktoken` token-window fallback (`{budget_id}::r{i}`).
   - [`HierarchicalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/hierarchical.py) (`strategy_name="hierarchical"`): Parent-child indexing emitting one full-budget parent (`{budget_id}::parent`, `level="parent"`) and `K` component children (`{budget_id}::{component_id}`, `level="child"`, `parent_chunk_id`).
5. **Embedding & LLM Strategies** ([`strategies/`](../backend/src/aie_estimator/generation/rag/chunking/strategies/)):
   - [`SemanticChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/semantic.py) (`strategy_name="semantic"`): Native async sentence splitting, batched `OpenAIEmbedder.embed_many()`, stdlib `cosine_similarity()`, and percentile breakpoint detection (`{budget_id}::sem{i}`).
   - [`PropositionalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/propositional.py) (`strategy_name="propositional"`): Bounded-concurrency (`asyncio.Semaphore`) structured proposition extraction via [`foundation/llm`](../backend/src/aie_estimator/foundation/llm/__init__.py) with per-component fallback (`{budget_id}::{component_id}::prop{j}`).
   - [`ContextualRetrievalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/contextual_retrieval.py) (`strategy_name="contextual_retrieval"`): Native `AsyncAnthropic` enrichment using ephemeral `cache_control` on `<document>{parent_doc}</document>`, first-component cache priming per budget, and cache-tier USD accounting via [`estimate_cached_cost()`](../backend/src/aie_estimator/foundation/llm/pricing.py).
6. **Transcript Topic Segmentation** ([`transcript.py`](../backend/src/aie_estimator/generation/rag/chunking/transcript.py)): Standalone async `TopicSegmentationChunker` (`strategy_name="topic_segmentation"`) consuming strict `TranscriptDocument` / `TranscriptMetadata` contracts. Parses `[HH:MM:SS] Speaker: text` turns (with untagged blank-line fallback), bypasses embedding calls when `< 3` utterances, detects topic shifts via `OpenAIEmbedder.embed_many()` + `cosine_similarity()` below `transcript_similarity_threshold` (`0.55`) with `min_chunk_tokens` (`50`) / `max_chunk_tokens` (`800`) guards, and emits `{meeting_id}::topic-{idx}` chunks with flat JSONB metadata (`chunk_type="transcript_topic"`).
7. **Strategy Registry** ([`dependencies/rag_dependencies.py`](../backend/src/aie_estimator/dependencies/rag_dependencies.py)): `get_chunker_registry()` maps all six `ChunkingStrategy` names to `Chunker | None` (returning `None` when required provider credentials are unset); [`RagIngestor`](../backend/src/aie_estimator/generation/rag/ingestor.py) (called by [`embeddings_router.py`](../backend/src/aie_estimator/api/embeddings_router.py)) dispatches `POST /api/v1/embeddings/ingest` via `request.strategy` (default `"structural"`), returns HTTP `503` if `None`, and records `ChunkingResult.extra_cost_usd` in telemetry.
8. **Curated Sample Datasets & Multi-Family Seed CLI**: [`budgets_sample.json`](../backend/data/samples/budgets_sample.json) (17 normalized `HistoricalBudget` records, 60 components), [`task_corpus.json`](../backend/data/samples/task_corpus.json) (60 `HistoricalBudget` records, 1,543 components with normalized `main_technology` labels), [`transcripts_sample.json`](../backend/data/samples/transcripts_sample.json) (5 pre-segmented transcripts, 11 `transcript_topic` segments), [`technical_docs_sample.json`](../backend/data/samples/technical_docs_sample.json) (4 pre-sectioned docs, 8 `doc_section` sections), and [`transcript_sample.txt`](../backend/data/samples/transcript_sample.txt) (PII-free multi-topic `[HH:MM:SS] Speaker: text` fixture), kept separate from the Session 6 offline ingestion catalog (`backend/data/catalog/catalog.yaml`). [`ingest_multi_index_s10.py`](../backend/scripts/ingest_multi_index_s10.py) idempotently seeds transcripts, technical docs, and `task_corpus.json` into PostgreSQL.
9. **Strategy Comparison & Evaluation** ([`comparison.py`](../backend/src/aie_estimator/generation/rag/analysis/comparison.py), [`compare_chunkers.py`](../backend/scripts/compare_chunkers.py), [`CHUNKING_COMPARISON.md`](../backend/src/aie_estimator/generation/rag/CHUNKING_COMPARISON.md)): Async `ChunkingComparator` computes corpus health stats (`n_chunks`, `min`/`p50`/`p95`/`max` via shared `percentile()`, `orphan < 20`, `obese > 800`, auxiliary + embedding USD cost, latency) and memoized top-`k` cosine retrieval, gracefully skipping `None` registry entries when credentials are unset. `evaluate_transcript_segmentation()` sweeps `TopicSegmentationChunker` thresholds on `TranscriptDocument` inputs.

---

## Usage Examples

```python
import asyncio
import json
from pathlib import Path

from aie_estimator.schemas.embeddings import HistoricalBudget
from aie_estimator.generation.rag.chunking.strategies.recursive import RecursiveChunker
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker

raw_budgets = json.loads(Path("backend/data/samples/budgets_sample.json").read_text(encoding="utf-8"))
budgets = [HistoricalBudget.model_validate(item) for item in raw_budgets]

structural_result = asyncio.run(JSONStructuralChunker().chunk(budgets))
recursive_result = asyncio.run(RecursiveChunker().chunk(budgets))
```

```python
from pathlib import Path

from aie_estimator.schemas.embeddings import TranscriptDocument, TranscriptMetadata
from aie_estimator.generation.rag.chunking.transcript import TopicSegmentationChunker

doc = TranscriptDocument(
    meeting_id="MTG-SAMPLE-01",
    raw_text=Path("backend/data/samples/transcript_sample.txt").read_text(encoding="utf-8"),
    metadata=TranscriptMetadata(meeting_date="2025-04-01", sector="finance", phase="discovery"),
)
transcript_result = asyncio.run(TopicSegmentationChunker(embedder=embedder).chunk([doc]))
```

```bash
# Run strategy comparison on sample budgets + transcript calibration and write Markdown report
# Windows wrapper (from backend/):
auto\compare_chunkers.cmd --json --plain-text --strategies all --queries default --show-stats --show-top-k 3 --resolve-parents --output src/aie_estimator/generation/rag/CHUNKING_COMPARISON.md
# or:
uv --directory backend run python scripts/compare_chunkers.py \
  --json --plain-text --strategies all --queries default \
  --show-stats --show-top-k 3 --resolve-parents \
  --output src/aie_estimator/generation/rag/CHUNKING_COMPARISON.md
```

---

## Technical Considerations

1. **Single-Schema RAG Boundary**: `generation/rag/` operates exclusively on `HistoricalBudget` (`components[]`) and `TranscriptDocument` (`raw_text`). Session 6's `CleanedBudget` (`phases[]`) and per-turn `Document` records remain isolated inside [`ingestion/parsers/`](../backend/src/aie_estimator/ingestion/parsers/). `TopicSegmentationChunker` stays standalone outside `Chunker(Protocol)` and `POST /api/v1/embeddings/ingest` until Pre-Session 08 (`s08.0`) unifies multi-document persistence.
2. **Concurrency-Safe Telemetry**: Returning an immutable `ChunkingResult` avoids mutable `self.last_extra_*` attributes that would race under concurrent FastAPI async requests.
3. **Client-Name & Speaker-PII Boundary**: `render_component_text()`, `serialize_budget()`, and `component_metadata()` intentionally exclude `client_metadata.name` so vector embeddings, filterable metadata payloads, and `budget_chunking_completed` logs do not leak client company names. `TopicSegmentationChunker` expects already-pseudonymized `raw_text` from `ingestion/pii/`, omits client names and `[Speakers: ...]` lists from embedded headers, and logs only aggregate counts via `transcript_chunking_completed`.
4. **JSONB-Compatible Hierarchy Metadata & `chunk_type` Derivation**: `HierarchicalChunker` and `TopicSegmentationChunker` store only flat JSON primitives (`level`, `parent_chunk_id`, `budget_id`, `client_sector`, `main_technology`, `year`, `complexity`, `estimated_hours`, `tech_stack`, or `meeting_id`, `block_index`, `speakers`, `dominant_speaker`, `start_timestamp`, `end_timestamp`, `utterance_count`, `chunk_type`) in `Chunk.metadata` for direct PostgreSQL `JSONB` filtering. `component_metadata()` emits all eight filterable component attributes (`budget_id`, `component_id`, `client_sector`, `main_technology`, `year`, `complexity`, `estimated_hours`, plus a list copy of `tech_stack`) and optional `module`. [`derive_chunk_type()`](../backend/src/aie_estimator/generation/rag/chunking/helpers.py) respects explicit `chunk.metadata["chunk_type"]` (e.g., `"transcript_topic"`) first and otherwise maps budget strategies deterministically (`"budget_parent"` for hierarchical parents, `"budget_proposition"` for propositional, `"budget_segment"` for recursive/semantic, and `"budget_component"` for structural/hierarchical children/contextual retrieval), while [`build_chunk_metadata()`](../backend/src/aie_estimator/generation/rag/chunking/helpers.py) enriches a shallow copy with `chunk_id` and `token_count` (omitting document-level `strategy`) without mutating caller dicts.
5. **Structured Telemetry**: Budget chunkers emit `budget_chunking_completed` (`strategy`, `budgets`, `chunks`, `tokens`, `latency_ms`) and `TopicSegmentationChunker` emits `transcript_chunking_completed` (`strategy`, `transcripts`, `chunks`, `tokens`, `latency_ms`) via `finalize_chunking_result()`, aligning field names with `embedding_batch_completed` in [`OpenAIEmbedder`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py). See [`docs/observability.md`](observability.md).
6. **ADR — Late Chunking Deferred**: Late Chunking feeds an entire document through a long-context transformer first, extracts token-level hidden states prior to pooling, and pools token embeddings per chunk span. Our configured embedding provider (`OpenAI` `text-embedding-3-small` via `OpenAIEmbedder`) is a hosted API returning a single already-pooled `1536`-dim vector per input string and does not expose token-level hidden states. Adopting Late Chunking is deferred unless self-hosting a long-context token-pooled model (e.g., `jina-embeddings-v3`).
7. **Optional `BudgetComponent.module` Byte-Identity**: [`helpers.py`](../backend/src/aie_estimator/generation/rag/chunking/helpers.py) renders `Module: {component.module}` in `_format_component_body` and persists `"module": component.module` in `component_metadata` only when `component.module is not None`, preserving byte-identical chunk text and metadata for `budgets_sample.json` while supporting modular budgets in `task_corpus.json`.
