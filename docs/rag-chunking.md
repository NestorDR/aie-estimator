# RAG Chunking Strategies & Embedding Schemas

## Overview

The RAG chunking layer converts normalized component-based historical budgets into embeddable chunks with contextual headers, filterable non-embedded metadata, and per-call telemetry:

1. **Embedding Pipeline Schemas** ([`embeddings.py`](../backend/src/aie_estimator/domain/schemas/embeddings.py)): Strict Pydantic v2 contracts (`ClientMetadata`, `BudgetComponent`, `HistoricalBudget`, `Chunk`, `ChunkingResult`, `EmbeddedChunk`, `EmbeddingIngestRequest`, `EmbeddingIngestStats`, `EmbeddingIngestResponse`) enforcing `extra="forbid"`, closed `Sector`/`Complexity`/`ChunkingStrategy` literals, non-empty collections, and non-negative numeric bounds.
2. **Async Chunker Protocol** ([`protocol.py`](../backend/src/aie_estimator/generation/rag/chunking/protocol.py)): Structural `Chunker(Protocol)` contract (`strategy_name: str` and `async def chunk(budgets) -> ChunkingResult`) returning an immutable `ChunkingResult(chunks, extra_api_calls, extra_cost_usd, latency_ms)` without mutable instance state.
3. **Structural JSON Chunker & Shared Helpers** ([`structural.py`](../backend/src/aie_estimator/generation/rag/chunking/structural.py), [`helpers.py`](../backend/src/aie_estimator/generation/rag/chunking/helpers.py)): `JSONStructuralChunker` (`strategy_name="structural"`) plus shared `serialize_budget()` (client-safe full-budget prose), `render_component_text()`, `component_metadata()`, and `finalize_chunking_result()`, producing 1:1 component-to-chunk records with `{budget_id}::{component_id}` identifiers and exact BPE `token_count` via [`count_tokens()`](../backend/src/aie_estimator/generation/rag/embedding/tokenizer.py).
4. **Deterministic Strategies** ([`strategies/`](../backend/src/aie_estimator/generation/rag/chunking/strategies/)):
   - [`RecursiveChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/recursive.py) (`strategy_name="recursive"`): Zero-LangChain native recursive separator splitting (`"\n\n"`, `"\n"`, `". "`, `" "`, `""`) targeting `512` tokens with `80` overlap tokens and `tiktoken` token-window fallback (`{budget_id}::r{i}`).
   - [`HierarchicalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/hierarchical.py) (`strategy_name="hierarchical"`): Parent-child indexing emitting one full-budget parent (`{budget_id}::parent`, `level="parent"`) and `K` component children (`{budget_id}::{component_id}`, `level="child"`, `parent_chunk_id`).
5. **Embedding & LLM Strategies** ([`strategies/`](../backend/src/aie_estimator/generation/rag/chunking/strategies/)):
   - [`SemanticChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/semantic.py) (`strategy_name="semantic"`): Native async sentence splitting, batched `OpenAIEmbedder.embed_many()`, stdlib `cosine_similarity()`, and percentile breakpoint detection (`{budget_id}::sem{i}`).
   - [`PropositionalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/propositional.py) (`strategy_name="propositional"`): Bounded-concurrency (`asyncio.Semaphore`) structured proposition extraction via [`foundation/llm`](../backend/src/aie_estimator/foundation/llm/__init__.py) with per-component fallback (`{budget_id}::{component_id}::prop{j}`).
   - [`ContextualRetrievalChunker`](../backend/src/aie_estimator/generation/rag/chunking/strategies/contextual_retrieval.py) (`strategy_name="contextual_retrieval"`): Native `AsyncAnthropic` enrichment using ephemeral `cache_control` on `<document>{parent_doc}</document>`, first-component cache priming per budget, and cache-tier USD accounting via [`estimate_cached_cost()`](../backend/src/aie_estimator/foundation/llm/pricing.py).
6. **Strategy Registry** ([`dependencies.py`](../backend/src/aie_estimator/dependencies.py)): `get_chunker_registry()` maps all six `ChunkingStrategy` names to `Chunker | None` (returning `None` when required provider credentials are unset); [`embeddings_router.py`](../backend/src/aie_estimator/api/embeddings_router.py) dispatches `POST /api/v1/embeddings/ingest` via `request.strategy` (default `"structural"`), returns HTTP `503` if `None`, and adds `ChunkingResult.extra_cost_usd` to `estimated_cost_usd`.
7. **Curated Sample Dataset** ([`budgets_sample.json`](../backend/data/samples/budgets_sample.json)): 17 normalized `HistoricalBudget` records (60 components) kept separate from the Session 6 offline ingestion catalog (`backend/data/catalog/catalog.yaml`).

---

## Usage Examples

```python
import asyncio
import json
from pathlib import Path

from aie_estimator.domain.schemas.embeddings import HistoricalBudget
from aie_estimator.generation.rag.chunking.strategies.recursive import RecursiveChunker
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker

raw_budgets = json.loads(Path("backend/data/samples/budgets_sample.json").read_text(encoding="utf-8"))
budgets = [HistoricalBudget.model_validate(item) for item in raw_budgets]

structural_result = asyncio.run(JSONStructuralChunker().chunk(budgets))
recursive_result = asyncio.run(RecursiveChunker().chunk(budgets))
```

---

## Technical Considerations

1. **Single-Schema RAG Boundary**: `generation/rag/` operates exclusively on `HistoricalBudget` (`components[]`). Session 6's `CleanedBudget` (`phases[]`) remains isolated inside [`ingestion/parsers/budget_json.py`](../backend/src/aie_estimator/ingestion/parsers/budget_json.py) so downstream chunking strategies and vector metadata filters avoid dual-schema branching and lossy field synthesis.
2. **Concurrency-Safe Telemetry**: Returning an immutable `ChunkingResult` avoids mutable `self.last_extra_*` attributes that would race under concurrent FastAPI async requests.
3. **Client-Name Omission**: `render_component_text()`, `serialize_budget()`, and `component_metadata()` intentionally exclude `client_metadata.name` so vector embeddings, filterable metadata payloads, and `budget_chunking_completed` logs do not leak client company names.
4. **JSONB-Compatible Hierarchy Metadata**: `HierarchicalChunker` stores only flat JSON primitives (`level`, `parent_chunk_id`, `budget_id`, `client_sector`, `main_technology`, `year`, `complexity`, `estimated_hours`) in `Chunk.metadata` for direct PostgreSQL `JSONB` filtering in Session 8.
5. **Structured Telemetry**: All chunkers emit `budget_chunking_completed` (`strategy`, `budgets`, `chunks`, `tokens`, `latency_ms`) via `finalize_chunking_result()`, aligning field names with `embedding_batch_completed` in [`OpenAIEmbedder`](../backend/src/aie_estimator/generation/rag/embedding/embedder.py). See [`docs/observability.md`](observability.md).
6. **ADR — Late Chunking Deferred**: Late Chunking feeds an entire document through a long-context transformer first, extracts token-level hidden states prior to pooling, and pools token embeddings per chunk span. Our configured embedding provider (`OpenAI` `text-embedding-3-small` via `OpenAIEmbedder`) is a hosted API returning a single already-pooled `1536`-dim vector per input string and does not expose token-level hidden states. Adopting Late Chunking is deferred unless self-hosting a long-context token-pooled model (e.g., `jina-embeddings-v3`).
