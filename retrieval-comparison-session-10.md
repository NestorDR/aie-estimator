# Session 10 Retrieval Pipeline Comparison (`s10.4`–`s10.6` vs. `s10.0` Baseline)

## 1. Benchmark Setup & Reproducibility

- **Corpus**: `86` documents (`1,622` chunks) in PostgreSQL `pgvector/pgvector:pg17`:
  - `17` historical budgets (`60` chunks, `2023–2024`) from [`budgets_sample.json`](backend/data/samples/budgets_sample.json)
  - `60` historical budgets (`1,543` chunks, `2022–2025`) from [`task_corpus.json`](backend/data/samples/task_corpus.json)
  - `5` meeting transcripts (`11` chunks, `2019–2024`) from [`transcripts_sample.json`](backend/data/samples/transcripts_sample.json)
  - `4` technical docs (`8` chunks, undated) from [`technical_docs_sample.json`](backend/data/samples/technical_docs_sample.json)
- **Golden Set**: `5` English queries in [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json) labeling all `year >= 2024` (`2024–2025`) matching budgets across the `77`-budget corpus (`17` `BUD-2024-*` + `60` `TASK-2022..2025-*`) to directly evaluate temporal decay (`D1` vs. `D0`). The original `17`-budget Pre-Session 10 golden set used by [`retrieval-comparison-pre-session-10.md`](retrieval-comparison-pre-session-10.md) is preserved in [`golden_retrieval_ps10.json`](backend/data/samples/golden_retrieval_ps10.json).
- **Embedding Model**: `text-embedding-3-small` (`1536` dimensions).
- **Reranker Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU inference).
- **Query Transform Model**: `reasoner-fast` (used only in `D2` when `transform=True`).
- **Cold Reranker Load**: `7017.25 ms` (measured once via `reranker.score("warmup query", ["warmup document"])` prior to timed runs).
- **Execution Protocol**: `k = 5`, `mode = "hybrid"`, `rerank = True`, `filters = SearchFilters(document_types=["historical_budget"], client_sectors=[sector])` (scoping SQL `filtered_candidates` per query to `176–255` sector chunks instead of all `1,603` budget chunks).
  - **D0** (`temporal_decay=False`, `transform=False`) and **D1** (`temporal_decay=True`, `transform=False`): `1` discarded warmup run + `3` measured warm runs per query (`15` samples per config).
  - **D2** (`temporal_decay=True`, `transform=True`): `1` measured run per query (`QueryTransformer.transform` -> `SemanticRetriever.search_by_queries` with `rerank_query=query`).
- **Retrieval Discipline Defaults**: `distance_threshold = 0.6`, `max_chunks_per_document = 2`, `recall_top_k = 50`, `rrf_k = 60`, `hnsw.ef_search = 40`, `temporal_decay_half_life_days = 900`.
- **Threshold Truncation Check**: `0` queries returned fewer than `5` chunks under `distance_threshold = 0.6` (`Queries < 5: none`).

## 2. 5-Query Artisanal Golden Set (`year >= 2024` Ground Truth)

| ID | Sector | Query | Relevant `budget_id` Labels (`year >= 2024`) |
| :--- | :--- | :--- | :--- |
| `Q1` | finance | Mobile banking application with OAuth 2.0 authentication, PSD2 open banking compliance, and a transaction ledger. | `BUD-2024-001`, `TASK-2024-0003`, `TASK-2024-0038`, `TASK-2024-0059` |
| `Q2` | ecommerce | Headless e-commerce storefront with a product catalog, shopping cart checkout, and personalized product recommendations. | `BUD-2024-005`, `BUD-2024-007`, `BUD-2024-017`, `TASK-2024-0009`, `TASK-2024-0012`, `TASK-2025-0017`, `TASK-2025-0025`, `TASK-2025-0043`, `TASK-2024-0060` |
| `Q3` | healthcare | Telemedicine platform for patient appointment scheduling and video consultations with HL7 FHIR integration and clinical records. | `BUD-2024-009`, `BUD-2024-010`, `TASK-2025-0011`, `TASK-2024-0028`, `TASK-2025-0053` |
| `Q4` | industrial | Industrial IoT platform ingesting sensor telemetry for predictive maintenance and SCADA equipment monitoring in a factory. | `BUD-2024-013`, `BUD-2024-015`, `TASK-2024-0016`, `TASK-2024-0023`, `TASK-2025-0042` |
| `Q5` | finance | Real-time payments gateway with fraud detection, settlement reconciliation, and a transaction ledger. | `BUD-2024-001`, `TASK-2024-0003`, `TASK-2024-0038`, `TASK-2025-0041`, `TASK-2024-0054`, `TASK-2024-0059` |

> **Note on Label Scope**: The original `17`-budget Pre-Session 10 golden set is preserved in [`golden_retrieval_ps10.json`](backend/data/samples/golden_retrieval_ps10.json). [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json) extends coverage to all `year >= 2024` (`2024–2025`) matching budgets across the `77`-budget corpus while treating older `2022–2023` budgets (`TASK-2022-*`, `TASK-2023-*`) as non-target matches so `D1` vs. `D0` directly measures temporal decay effectiveness. Because `k = 5` caps unique retrieved documents below `|relevant|` for `Q2` (`9` labels) and `Q5` (`6` labels), we report both raw `Mean R@5` and `Norm R@5` (`unique_hits / min(5, |relevant|)`).

## 3. Comparison vs. `s10.0` Config D Baseline

### Config-Level Summary

| Config | Corpus | Transform | Temporal Decay | Mean P@5 | Mean R@5 | Norm R@5 | Median Latency (ms) | p95 Latency (ms) | Median Transform (ms) | Median Embed (ms) | Median DB (ms) | Median Rerank (ms) | Queries < 5 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`s10.0` Config D** (Baseline, `golden_retrieval_ps10.json`) | `17` budgets (`60` chunks) | `False` | `False` | `0.7600` | `0.9000` | `0.9000` | `276.23` | `884.33` | `0.00` | `163.00` | `6.00` | `101.00` | none |
| **D0** (Expanded corpus + `client_sectors`, decay off) | `77` budgets (`176–255` sector chunks) | `False` | `False` | `0.6400` | `0.4433` | `0.5100` | `592.23` | `947.58` | `0.00` | `186.00` | `16.00` | `379.00` | none |
| **D1** (+ Temporal Decay) | `77` budgets (`176–255` sector chunks) | `False` | `True` | `0.9200` | `0.6289` | `0.7200` | `751.73` | `818.45` | `0.00` | `180.00` | `17.00` | `540.00` | none |
| **D2** (+ Query Transform & Decay) | `77` budgets (`176–255` sector chunks) | `True` | `True` | `0.9200` | `0.6289` | `0.7200` | `5794.69` | `7390.99` | `4417.00` | `211.00` | `29.00` | `603.00` | none |

### Per-Query Breakdown (`D0` / `D1` / `D2`)

| Query | D0 P@5 / R@5 / Norm R@5 | D1 P@5 / R@5 / Norm R@5 | D2 P@5 / R@5 / Norm R@5 | D2 Strategy (`sub_queries`, `transform_ms`) | D0 Retrieved Budgets | D1 Retrieved Budgets | D2 Retrieved Budgets |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Q1` | `0.8000` / `0.7500` / `0.7500` | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `decomposition` (`4`, `3544 ms`) | `BUD-2024-001` x2, `TASK-2024-0059`, `TASK-2022-0032`, `TASK-2024-0003` | `BUD-2024-001` x2, `TASK-2024-0059`, `TASK-2024-0003`, `TASK-2024-0038` | `BUD-2024-001` x2, `TASK-2024-0059`, `TASK-2024-0003`, `TASK-2024-0038` |
| `Q2` | `0.8000` / `0.3333` / `0.6000` | `1.0000` / `0.4444` / `0.8000` | `1.0000` / `0.4444` / `0.8000` | `decomposition` (`3`, `531 ms`) | `BUD-2024-005` x2, `TASK-2023-0046`, `TASK-2025-0017`, `TASK-2024-0060` | `BUD-2024-005` x2, `TASK-2025-0017`, `TASK-2025-0025`, `TASK-2024-0060` | `BUD-2024-005` x2, `TASK-2025-0017`, `TASK-2025-0025`, `TASK-2024-0060` |
| `Q3` | `0.4000` / `0.2000` / `0.2000` | `1.0000` / `0.6000` / `0.6000` | `1.0000` / `0.6000` / `0.6000` | `decomposition` (`4`, `6574 ms`) | `BUD-2024-009` x2, `TASK-2022-0036`, `TASK-2023-0048`, `TASK-2022-0039` | `TASK-2025-0053`, `TASK-2025-0011` x2, `TASK-2025-0053`, `BUD-2024-009` | `TASK-2025-0053`, `TASK-2025-0011` x2, `TASK-2025-0053`, `BUD-2024-009` |
| `Q4` | `0.8000` / `0.6000` / `0.6000` | `1.0000` / `0.6000` / `0.6000` | `1.0000` / `0.6000` / `0.6000` | `expansion` (`4`, `4417 ms`) | `BUD-2024-013` x2, `TASK-2023-0022`, `TASK-2024-0016`, `TASK-2025-0042` | `TASK-2025-0042` x2, `BUD-2024-013` x2, `TASK-2024-0016` | `TASK-2025-0042` x2, `BUD-2024-013` x2, `TASK-2024-0016` |
| `Q5` | `0.4000` / `0.3333` / `0.4000` | `0.6000` / `0.5000` / `0.6000` | `0.6000` / `0.5000` / `0.6000` | `decomposition` (`4`, `5310 ms`) | `BUD-2024-003` x2, `BUD-2024-001`, `TASK-2024-0059`, `TASK-2022-0032` | `BUD-2024-003` x2, `BUD-2024-001`, `TASK-2024-0059`, `TASK-2025-0041` | `BUD-2024-003` x2, `BUD-2024-001`, `TASK-2024-0059`, `TASK-2025-0041` |

### Targeted `s10.5` & `s10.6` Live Feature Verification

| Capability | Live Check | Observed Outcome |
| :--- | :--- | :--- |
| **Cascading Router (`s10.5`)** | Budget, meeting, tech-doc, and ambiguous queries | Budget/meeting/tech queries resolved at Level 1 `rules` (`0 ms`, `\$0`); ambiguous `"FHIR patient mapping strategy"` resolved at Level 2 `classifier` (`technical_doc`, `5842 ms`, `\$0.0002608`). |
| **`tech_stack` OR-Overlap (`s10.6`)** | `tech_stack=["django"]` & `tech_stack=["webrtc", "fhir"]` | `["django"]` scoped `filtered_candidates={"historical_budget": 8}` (`empty_reason=threshold_excluded_all` on unrelated query); `["webrtc", "fhir"]` scoped `27` candidates and returned `5/5` matching chunks. |
| **Family-Aware `year_min` (`s10.6`)** | `year_min=2023` across `["meeting_transcript", "technical_doc"]` | `filtered_candidates={"meeting_transcript": 8, "technical_doc": 8}`; excluded `2019-06-01` transcript, returned `2024-02-14` transcript + `technical_doc`. |
| **Zero-Cardinality Diagnostic (`s10.6`)** | `main_technology="COBOL"` | `filtered_candidates={"all": 0}`, `results=0`, `low_confidence=True`, `temporal_decay_applied=False`, emitted `WARNING vector_chunks_searched empty_reason=filters_matched_zero`. |

## 4. Conclusions

- **Temporal decay (`D1` vs. `D0`) delivers major precision and recall gains under `year >= 2024` ground truth**: Enabling `TEMPORAL_DECAY_ENABLED=true` improves `Mean P@5` from `0.6400` to **`0.9200`** (`+0.2800`), `Mean R@5` from `0.4433` to **`0.6289`** (`+0.1856`), and `Norm R@5` from `0.5100` to **`0.7200`** (`+0.2100`), with `D1` at `751.73 ms` median (`818.45 ms` p95) vs. `D0` at `592.23 ms` median (`947.58 ms` p95). Across every query (`Q1`–`Q5`), `D1` displaces older `2022–2023` matches (`TASK-2022-0032`, `TASK-2023-0046`, `TASK-2022-0036`, `TASK-2023-0048`, `TASK-2022-0039`, `TASK-2023-0022`) with `2024–2025` matches (`TASK-2024-0038`, `TASK-2025-0025`, `TASK-2025-0053`, `TASK-2025-0011`, `TASK-2025-0041`), reaching `1.0000` `P@5` on `Q1`–`Q4` and `1.0000` `R@5` on `Q1`.
- **`client_sectors` hard filtering eliminates cross-sector sub-query drift in `D2`**: Scoping `D0`–`D2` with `client_sectors=[sector]` (`176–255` candidates vs. `1,603` total budget chunks) prevents decomposed `D2` sub-queries from drifting into unrelated sectors (lifting `Q1` `D2` from `P@5 = 0.4000` / `R@5 = 0.2500` unscoped to **`P@5 = 1.0000` / `R@5 = 1.0000`**), so `D2` now matches `D1` identically on every query (`Q1`–`Q5`: `Mean P@5 = 0.9200`, `Mean R@5 = 0.6289`, `Norm R@5 = 0.7200`).
- **Reranking, DB scaling & `D2` latency trade-off**: With `client_sectors` hard filtering, median DB time drops to `16.00–17.00 ms` (`D0`/`D1`) and `29.00 ms` (`D2`), while CPU reranking on `50` candidates remains `379.00–540.00 ms` (`D0`/`D1`) and `603.00 ms` (`D2`). Query transformation (`D2`) adds `4417.00 ms` median LLM latency (`5794.69 ms` median, `7390.99 ms` p95), making `transform=False` preferable when low latency is required on well-scoped sector queries.
- **Targeted `s10.5`/`s10.6` verification & Session 11 ground truth**: All four targeted live checks passed (`rules` at `0 ms` / `classifier` at `5842 ms`, `tech_stack` OR-overlap scoping `8`/`27` candidates, family-aware `year_min=2023`, and `filters_matched_zero` zero-cardinality diagnostics). Extending [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json) with `meeting_transcript` and `technical_doc` labels remains a Session 11 (`s11.6`) priority alongside RAGAS evaluation.
- **Operational defaults (`true` across all 4 stages)**: `QUERY_TRANSFORM_ENABLED=true`, `RERANKER_ENABLED=true`, `ROUTING_ENABLED=true`, and `TEMPORAL_DECAY_ENABLED=true` are enabled by default in `Settings` and `.env.example` (each overridable per request via `transform`, `rerank`, `routing`, and `temporal_decay`).
