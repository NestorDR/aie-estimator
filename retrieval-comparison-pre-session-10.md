# Retrieval & Cross-Encoder Reranking Comparison (A/B/C/D)

## 1. Benchmark Setup & Reproducibility

- **Corpus**: `17` historical budgets (`60` structural chunks) from [`budgets_sample.json`](backend/data/samples/budgets_sample.json) stored in PostgreSQL `pgvector/pgvector:pg17`.
- **Golden Set**: `5` English queries graded by `budget_id` in [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json).
- **Benchmark CLI**: [`eval_reranking_s10.py`](backend/scripts/eval_reranking_s10.py) (wrapper: [`eval_reranking_s10.cmd`](backend/auto/eval_reranking_s10.cmd)), invoking `SemanticRetriever.search` in-process (`uv --directory backend run python scripts/eval_reranking_s10.py`).
- **Embedding Model**: `text-embedding-3-small` (`1536` dimensions).
- **Reranker Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU inference).
- **Cold Reranker Load**: `6024.52 ms` (measured once via `reranker.score("warmup query", ["warmup document"])` prior to timed runs).
- **Execution Protocol**: `k = 5`, `1` discarded warmup run + `3` measured warm runs per `(config, query)` pair (`15` measured samples per config).
- **Retrieval Discipline Defaults**: `distance_threshold = 0.6`, `max_chunks_per_budget = 2`, `recall_top_k = 50`, `rrf_k = 60`, `hnsw.ef_search = 40`.
- **Threshold Truncation Check**: `0` queries returned fewer than `5` chunks under `distance_threshold = 0.6` across all four configurations (`Queries < 5: none`).

## 2. 5-Query Artisanal Golden Set

| ID | Sector | Query | Relevant `budget_id` Labels |
| :--- | :--- | :--- | :--- |
| `Q1` | finance | Mobile banking application with OAuth 2.0 authentication, PSD2 open banking compliance, and a transaction ledger. | `BUD-2024-001`, `BUD-2024-003` |
| `Q2` | ecommerce | Headless e-commerce storefront with a product catalog, shopping cart checkout, and personalized product recommendations. | `BUD-2024-005`, `BUD-2024-006`, `BUD-2024-007`, `BUD-2024-017` |
| `Q3` | healthcare | Telemedicine platform for patient appointment scheduling and video consultations with HL7 FHIR integration and clinical records. | `BUD-2024-009`, `BUD-2024-010` |
| `Q4` | industrial | Industrial IoT platform ingesting sensor telemetry for predictive maintenance and SCADA equipment monitoring in a factory. | `BUD-2024-013`, `BUD-2024-015` |
| `Q5` | finance | Real-time payments gateway with fraud detection, settlement reconciliation, and a transaction ledger. | `BUD-2024-003`, `BUD-2024-001` |

## 3. A/B/C/D Comparison & Per-Query Breakdown

### Config-Level Summary

| Config | Mode | Rerank | Mean P@5 | Mean R@5 | Median Latency (ms) | p95 Latency (ms) | Median Embed (ms) | Median DB (ms) | Median Rerank (ms) | Queries < 5 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A** (Vector, no rerank) | `vector` | `False` | `0.7200` | `0.9000` | `179.45` | `337.05` | `173.00` | `5.00` | `0.00` | none |
| **B** (Hybrid, no rerank) | `hybrid` | `False` | `0.7200` | `0.9000` | `176.36` | `199.42` | `167.00` | `6.00` | `0.00` | none |
| **C** (Vector + Rerank) | `vector` | `True` | `0.7600` | `0.9000` | `266.69` | `858.73` | `164.00` | `5.00` | `89.00` | none |
| **D** (Hybrid + Rerank) | `hybrid` | `True` | `0.7600` | `0.9000` | `276.23` | `884.33` | `163.00` | `6.00` | `101.00` | none |

### Per-Query Precision@5 & Retrieved Budgets

| Query | A/B P@5 | C/D P@5 | A/B R@5 | C/D R@5 | A/B Retrieved Budgets | C/D Retrieved Budgets |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `Q1` | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `BUD-2024-001`, `BUD-2024-001`, `BUD-2024-003`, `BUD-2024-003`, `BUD-2024-002` | `BUD-2024-001`, `BUD-2024-001`, `BUD-2024-016`, `BUD-2024-003`, `BUD-2024-003` |
| `Q2` | `0.8000` | `0.8000` | `0.5000` | `0.5000` | `BUD-2024-005`, `BUD-2024-005`, `BUD-2024-017`, `BUD-2024-017`, `BUD-2024-008` | `BUD-2024-005`, `BUD-2024-005`, `BUD-2024-017`, `BUD-2024-017`, `BUD-2024-008` |
| `Q3` | `0.6000` | **`0.8000`** | `1.0000` | `1.0000` | `BUD-2024-009`, `BUD-2024-009`, `BUD-2024-012`, `BUD-2024-010`, `BUD-2024-011` | `BUD-2024-009`, `BUD-2024-009`, `BUD-2024-010`, `BUD-2024-012`, `BUD-2024-010` |
| `Q4` | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `BUD-2024-013`, `BUD-2024-013`, `BUD-2024-015`, `BUD-2024-014`, `BUD-2024-015` | `BUD-2024-013`, `BUD-2024-013`, `BUD-2024-015`, `BUD-2024-010`, `BUD-2024-015` |
| `Q5` | `0.6000` | `0.6000` | `1.0000` | `1.0000` | `BUD-2024-003`, `BUD-2024-003`, `BUD-2024-001`, `BUD-2024-006`, `BUD-2024-006` | `BUD-2024-003`, `BUD-2024-003`, `BUD-2024-001`, `BUD-2024-006`, `BUD-2024-006` |

- `Q3` (healthcare) drove the precision gain: cross-encoder scoring promoted a second `BUD-2024-010` chunk into top-5 ahead of `BUD-2024-011` and moved `BUD-2024-010` from rank 4 to rank 3 (`P@5`: `0.6000` -> `0.8000`).
- `Q2` (ecommerce) capped at `R@5 = 0.5000` in all four configs because `max_chunks_per_budget = 2` with `k = 5` allocates `4` of the `5` slots to `BUD-2024-005` (`x2`) and `BUD-2024-017` (`x2`), leaving at most `1` slot for the remaining two relevant budgets (`BUD-2024-006`, `BUD-2024-007`).
- `Q1` dominated p95 latency (`852.41 ms` in C, `883.23 ms` in D) because it recalled the largest candidate pool (`17` chunks vs. `10`–`14` for `Q2`–`Q5`) for CPU cross-encoder scoring.

## 4. Conclusions

Adopt **Config D (`hybrid` + cross-encoder reranking)** for `aie-estimator`. Enabling `cross-encoder/ms-marco-MiniLM-L-6-v2` raised mean `Precision@5` from `0.7200` to `0.7600` (`+5.6%` relative) while maintaining `0.9000` mean `Recall@5`, at a median warm reranking cost of `101 ms` (`p95` end-to-end `884 ms`). Because full LLM estimation takes `3`–`15 s`, that `~100 ms` overhead is negligible and pays off through cleaner historical context injected into the prompt. Hybrid search adds only `1 ms` median database time over vector-only (`6 ms` vs. `5 ms`) while preserving exact matching for technical terms and standards (`PSD2`, `HL7 FHIR`, `SCADA`, `OAuth 2.0`), and the `6024.52 ms` cold load is paid once per server process via the cached `CrossEncoderReranker` singleton.
